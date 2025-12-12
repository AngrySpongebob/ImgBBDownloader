"""
Multi-threaded Image Downloader (多线程ImgBB图片下载器)
Copyright (c) 2025 J1rrwhy

This project is licensed under the MIT License - see the LICENSE file for details.
"""

import argparse
import http.client
import logging
import os
import random
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from typing import List, Dict, Optional

import requests
import urllib3
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type, before_sleep_log

# 配置日志（仅文件输出，避免控制台干扰）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='download_log.txt',
    filemode='a'
)
logger = logging.getLogger(__name__)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 全局锁
lock = threading.Lock()
counter_lock = threading.Lock()
# 控制台输出锁
print_lock = threading.Lock()
# 全局状态
is_running = True
task_stats = {
    "completed": 0,
    "failed": 0,
    "skipped": 0,
    "resumed": 0
}
# 支持的格式
SUPPORT_FORMATS = ["webp", "png", "jpg", "jpeg"]
# 随机延迟范围（秒）
REQUEST_DELAY_RANGE = (1, 3)
# 下载速率限制（字节/秒）
DOWNLOAD_SPEED_LIMIT = 1024 * 512  # 512KB/s


def validate_format(target_format: str) -> str:
    fmt = target_format.lower()
    if fmt not in SUPPORT_FORMATS:
        raise ValueError(f"不支持的格式：{target_format}，仅支持：{SUPPORT_FORMATS}")
    return fmt


def update_stats(key: str, delta: int = 1) -> None:
    with counter_lock:
        task_stats[key] += delta


def rate_limited_write(chunk: bytes, file_obj, speed_limit: int) -> None:
    chunk_size = len(chunk)
    delay = chunk_size / speed_limit
    time.sleep(delay)
    file_obj.write(chunk)


def get_resume_position(save_path: str) -> int:
    if not os.path.exists(save_path):
        return 0
    try:
        return os.path.getsize(save_path)
    except Exception:
        return 0


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=10),
    retry=retry_if_exception_type(
        (http.client.IncompleteRead,
         requests.exceptions.ConnectionError,
         requests.exceptions.Timeout,
         requests.exceptions.ChunkedEncodingError)
    ),
    reraise=True,
    before_sleep=before_sleep_log(logger, logging.WARNING)
)
def download_image_content(url: str, base_headers: Dict[str, str], resume_pos: int = 0) -> tuple:
    session = requests.Session()
    full_headers = {
        'Accept': 'image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8',
        'Accept-Encoding': 'gzip, deflate, br',
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        'Cache-Control': 'no-cache',
        'Pragma': 'no-cache',
        'Sec-Fetch-Dest': 'image',
        'Sec-Fetch-Mode': 'no-cors',
        'Sec-Fetch-Site': 'cross-site',
        'Range': f'bytes={resume_pos}-' if resume_pos > 0 else '',
        **base_headers
    }

    try:
        delay = random.uniform(*REQUEST_DELAY_RANGE)
        time.sleep(delay)

        response = session.get(
            url,
            headers=full_headers,
            timeout=60,
            stream=True,
            verify=False,
            allow_redirects=True
        )
        response.raise_for_status()

        if resume_pos > 0 and response.status_code != 206:
            logger.warning(f"服务端不支持断点续传，重新下载整个文件：{url}")
            resume_pos = 0

        return response, session, resume_pos
    except Exception as e:
        session.close()
        raise e


def check_file_complete(url: str, save_path: str, headers: Dict[str, str]) -> bool:
    if not os.path.exists(save_path):
        return False

    try:
        head_response = requests.head(
            url,
            headers=headers,
            verify=False,
            timeout=10,
            allow_redirects=True
        )
        head_response.raise_for_status()
        remote_size = int(head_response.headers.get('Content-Length', 0))
        local_size = os.path.getsize(save_path)

        if local_size == remote_size and local_size > 0:
            return True
        elif 0 < local_size < remote_size:
            update_stats("resumed")
            return False
    except Exception:
        pass
    return False


def download_and_convert_image(url: str, save_dir: str, target_format: str, task_id: int,
                               filename: Optional[str] = None) -> None:
    thread_name = threading.current_thread().name

    if not is_running:
        update_stats("skipped")
        return
    # 原始文件类型
    original_format = "webp"
    # 目标文件类型
    target_format = target_format.lower()
    # 默认文件名为原始URL中的文件名
    default_filename = url.split("/")[-1].split(".")[0]

    if filename:
        save_filename = f"{filename}_{default_filename}"
    else:
        save_filename = default_filename

    save_filename = f"{save_filename}.{target_format}"
    save_path = os.path.join(save_dir, save_filename)

    base_headers = {
        'origin': 'https://ibb.co',
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    # 检查文件是否完整
    if check_file_complete(url, save_path, base_headers):
        with print_lock:
            print(f"✅ {thread_name}（任务{task_id}）：文件已完整，跳过 {save_path}")
        update_stats("completed")
        return

    # 获取断点续传位置
    resume_pos = get_resume_position(save_path)
    response = None
    session = None
    try:
        with print_lock:
            print(f"🔄 {thread_name}（任务{task_id}）：开始下载 {url}")

        # 下载图片
        response, session, resume_pos = download_image_content(url, base_headers, resume_pos)

        if target_format == original_format:
            with lock:
                mode = "ab" if resume_pos > 0 else "wb"
                with open(save_path, mode) as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if not is_running:
                            with print_lock:
                                print(f"⚠️  {thread_name}（任务{task_id}）：写入中断 {save_path}")
                            update_stats("skipped")
                            return
                        # 限速写入
                        rate_limited_write(chunk, f, DOWNLOAD_SPEED_LIMIT)

            with print_lock:
                print(f"✅ {thread_name}（任务{task_id}）：下载完成 {save_path}（格式一致）")

            if check_file_complete(url, save_path, base_headers):
                update_stats("completed")
            else:
                raise Exception("文件下载不完整")
        else:
            # 转换格式流程
            content = b""
            if resume_pos > 0:
                with open(save_path, "rb") as f:
                    content = f.read()

            for chunk in response.iter_content(chunk_size=8192):
                if not is_running:
                    update_stats("skipped")
                    return
                content += chunk
                time.sleep(len(chunk) / DOWNLOAD_SPEED_LIMIT)

            with print_lock:
                print(f"🔧 {thread_name}（任务{task_id}）：开始转换图片格式...")

            with Image.open(BytesIO(content)) as img:
                if target_format in ["jpg", "jpeg"] and img.mode in ("RGBA", "P"):
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    bg.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else img)
                    img = bg
                elif target_format == "png" and img.mode != "RGBA":
                    img = img.convert("RGBA")

                with lock:
                    img.save(save_path, format=target_format.upper(), optimize=True)

            with print_lock:
                print(f"✅ {thread_name}（任务{task_id}）：转换保存 {save_path}（{original_format}→{target_format}）")
            update_stats("completed")

    except Exception as e:
        # 异常处理
        with print_lock:
            error_msg = str(e)
            if "IncompleteRead" in error_msg or "Connection broken" in error_msg:
                print(f"❌ {thread_name}（任务{task_id}）：下载中断 {url} - {error_msg}（已保留断点）")
            else:
                print(f"❌ {thread_name}（任务{task_id}）：处理失败 {url} - {error_msg}")
                if os.path.exists(save_path) and not "IncompleteRead" in error_msg:
                    os.remove(save_path)
        update_stats("failed")
    finally:
        if response:
            response.close()
        if session:
            session.close()


def get_img_name(html_str: str) -> Optional[str]:
    pattern = r'<meta.*?property="og:title".*?content="(.*?)".*?/?>'
    match = re.search(pattern, html_str, re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else None


def get_img_url(url: str) -> Optional[Dict[str, Optional[List[str]] | Optional[str]]]:
    data: Dict[str, Optional[List[str]] | Optional[str]] = {
        'name': None,
        'urls': []
    }
    headers = {
        'origin': 'https://ibb.co',
        'referer': url,
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
    }

    url = url + '/embeds'
    try:
        rsp = requests.get(url, verify=False, headers=headers, timeout=20)
        rsp.raise_for_status()
        rsp_text = rsp.text
    except Exception as e:
        print(f"获取页面失败：{e}")
        return None

    img_name = get_img_name(html_str=rsp_text)
    data['name'] = img_name
    # 匹配form表单中的token值
    pattern = r'PF\.obj\.config\.auth_token\s*=\s*["\']([a-f0-9]+)["\']'
    match = re.search(pattern, rsp_text)
    if not match:
        print(f"未匹配到token值：", rsp_text[:1000])
        return None

    auth_token = match.group(1)
    pattern = r"https?://[^/]+/album/([^/]+)/embeds"
    match = re.search(pattern, url)
    if not match:
        print(f"未匹配到album_id：{url}")
        return None
    album_id = match.group(1)
    path_name = f"/album/{album_id}/embeds"

    form_data = {
        "auth_token": auth_token,
        'pathname': path_name,
        'action': 'get-album-contents',
        'albumid': album_id
    }
    new_headers = {
        'referer': url,
        'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36',
        'origin': 'https://ibb.co'
    }
    try:
        rsp = requests.post('https://ibb.co/json', data=form_data, verify=False, headers=new_headers, timeout=20)
        rsp.raise_for_status()
        img_list = rsp.json().get('contents', [])
        data['urls'] = []
        for item in img_list:
            img_url = item.get('url') or item.get('image_url') or item.get('src')
            if img_url:
                data['urls'].append(img_url)
        print(f"✅ 解析到 {len(data['urls'])} 张图片URL")
        return data
    except Exception as e:
        print(f"获取图片列表失败：{e}")
        return None


def handle_exit(signum: int, frame) -> None:
    global is_running
    with print_lock:
        print("\n\n⚠️  接收到退出信号（Ctrl+C），正在停止任务...")
    is_running = False
    with print_lock:
        print("✅ 断点已保存，重新运行可续传未完成的文件")


def main() -> None:
    global is_running
    signal.signal(signal.SIGINT, handle_exit)

    parser = argparse.ArgumentParser(description="ImgBB图片下载器")
    parser.add_argument("--url", "-u", required=True, help="图库链接，如：https://ibb.co/album/xxx")
    parser.add_argument("--format", "-f", default='webp', help=f"目标格式：{SUPPORT_FORMATS}")
    parser.add_argument("--dir", "-d", default="./downloaded_images", help="保存目录")
    parser.add_argument("--threads", "-t", type=int, default=2, help="线程数（建议2-3）")
    parser.add_argument("--speed-limit", default=512, type=int, help="下载速率限制(KB/s)")
    args = parser.parse_args()

    # 更新速率限制
    global DOWNLOAD_SPEED_LIMIT
    DOWNLOAD_SPEED_LIMIT = args.speed_limit * 1024

    try:
        target_format = validate_format(args.format)
    except ValueError as e:
        print(f"参数错误：{e}")
        return

    # 打印基础信息
    print("=" * 80)
    print("📥 ImgBB图片下载器")
    print("=" * 80)
    print(f"📌 目标相册：{args.url}")
    print(f"🎨 目标格式：{target_format}")
    print(f"📁 保存目录：{args.dir}")
    print(f"⚡ 线程数量：{args.threads}")
    print(f"🚦 速率限制：{args.speed_limit}KB/s")
    print("=" * 80)
    print(f"\n🔍 正在解析相册链接...")

    # 解析图片URL
    img_url_data = get_img_url(args.url)
    if not img_url_data or not img_url_data['urls']:
        print("❌ 未获取到任何图片URL，程序退出")
        return

    img_urls = img_url_data['urls']
    total_tasks = len(img_urls)
    print(f"\n🚀 开始提交任务（总计{total_tasks}个）...")
    print("-" * 80)

    # 创建保存目录
    album_name = img_url_data['name'] or '默认相册'
    save_dir = os.path.join(args.dir, album_name)
    os.makedirs(save_dir, exist_ok=True)

    # 提交任务到线程池
    futures = []
    with ThreadPoolExecutor(max_workers=args.threads, thread_name_prefix="Img-DL") as executor:
        try:
            for idx, url in enumerate(img_urls, 1):
                if not is_running:
                    print(f"\n⚠️  程序终止，停止提交第{idx}个任务")
                    break
                # 提交任务
                future = executor.submit(
                    download_and_convert_image,
                    url,
                    save_dir,
                    target_format,
                    idx,
                    filename=f"img_{idx}"
                )
                futures.append(future)

            # 等待任务完成
            completed_futures = 0
            print(f"\n🔄 开始处理任务（按Ctrl+C中断）...")
            print("-" * 80)

            for future in as_completed(futures):
                completed_futures += 1
                try:
                    future.result()
                    with print_lock:
                        print(f"\r📊 全局进度：{completed_futures}/{len(futures)} 个任务已处理", end="")
                        sys.stdout.flush()
                except Exception as e:
                    with print_lock:
                        if "程序已退出" not in str(e):
                            print(f"\n❌ 第{completed_futures}个任务异常：{e}")

        except KeyboardInterrupt:
            with print_lock:
                print(f"\n⚠️  用户中断，正在关闭线程池...")
        finally:
            if not is_running:
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True)

    # 最终统计
    with print_lock:
        print("\n\n" + "=" * 80)
        print(f"📊 最终统计（总计{total_tasks}张）：")
        print(f"   ├─ 已完成：{task_stats['completed']} 张")
        print(f"   ├─ 失败：{task_stats['failed']} 张")
        print(f"   ├─ 跳过：{task_stats['skipped']} 张")
        print(f"   └─ 未执行：{total_tasks - task_stats['completed'] - task_stats['failed'] - task_stats['skipped']} 张")
        print("=" * 80)
        print("\n🎉 任务执行完成！")


if __name__ == '__main__':
    main()
