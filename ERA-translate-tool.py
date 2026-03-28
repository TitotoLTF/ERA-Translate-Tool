#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import time
import threading
from collections import defaultdict
import requests
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==================== 配置区 ====================
# 每次最多翻译多少句（避免超长）
BATCH_SIZE = 20
# 缓存已翻译内容，避免重复调用
CACHE_FILE = "translation_cache.json"
# 并发线程数
MAX_WORKERS = 3
# ==============================================

PLACEHOLDER_PATTERN = re.compile(r'%[^%\s]+?[:\(].*?%')

def extract_placeholders(text):
    """将 %VAR% 类占位符替换为 {VAR_0}，并返回占位符列表"""
    placeholders = []
    def replacer(match):
        ph = match.group(0)
        placeholders.append(ph)
        return f"{{VAR_{len(placeholders)-1}}}"
    cleaned = PLACEHOLDER_PATTERN.sub(replacer, text)
    return cleaned, placeholders

def restore_placeholders(translated, placeholders):
    """将 {VAR_0} 替换回原始占位符"""
    result = translated
    for i, ph in enumerate(placeholders):
        result = result.replace(f"{{VAR_{i}}}", ph)
    return result

def contains_japanese(text):
    """判断是否包含日文字符（包括汉字、假名）"""
    # 平假名、片假名、汉字、以及常见的日文标点
    return bool(re.search(r'[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3000-\u303f]', text))

def call_deepseek_api(texts, api_key, model_name="deepseek-chat", max_retries=3, custom_prompt=""):
    """调用 DeepSeek API 批量翻译"""
    for attempt in range(max_retries):
        try:
            # 使用自定义提示词或默认提示词
            if custom_prompt:
                prompt = custom_prompt.replace("{provider}", "DeepSeek").replace("{model}", model_name)
                prompt += "\n\n以下是需要翻译的句子（格式：[序号] 原文）:\n"
            else:
                prompt = (
                    "你是一个专业的日语到中文游戏本地化翻译员。"
                    "请仅返回翻译结果，不要解释，不要添加额外内容。"
                    "保持语气符合成人向视觉小说风格，用词自然流畅。"
                    "\n\n以下是需要翻译的句子（格式：[序号] 原文）:\n"
                )
            
            for i, t in enumerate(texts):
                prompt += f"[{i}] {t}\n"
            
            response = requests.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 2000
                },
                timeout=60
            )
            response.raise_for_status()
            content = response.json()['choices'][0]['message']['content'].strip()

            # 解析 [0] 译文\n[1] 译文...
            translations = {}
            lines = content.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('[') and '] ' in line:
                    try:
                        idx_str = line[1:line.index(']')]
                        trans_text = line[line.index('] ') + 2:]
                        translations[int(idx_str)] = trans_text
                    except:
                        continue

            # 按顺序返回
            result = []
            for i in range(len(texts)):
                if i in translations:
                    result.append(translations[i])
                else:
                    result.append(texts[i])  # fallback
            return result

        except Exception as e:
            print(f"API 调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError("DeepSeek API 调用多次失败")

def call_gemini_api(texts, api_key, model_name="gemini-2.0-flash", max_retries=3, custom_prompt=""):
    """调用 Google Gemini API 批量翻译"""
    for attempt in range(max_retries):
        try:
            # 使用自定义提示词或默认提示词
            if custom_prompt:
                prompt = custom_prompt.replace("{provider}", "Gemini").replace("{model}", model_name)
                prompt += "\n\n以下是需要翻译的句子（格式：[序号] 原文）:\n"
            else:
                prompt = (
                    "你是一个专业的日语到中文游戏本地化翻译员。"
                    "请仅返回翻译结果，不要解释，不要添加额外内容。"
                    "保持语气符合成人向视觉小说风格，用词自然流畅。"
                    "\n\n以下是需要翻译的句子（格式：[序号] 原文）:\n"
                )
            
            for i, t in enumerate(texts):
                prompt += f"[{i}] {t}\n"
            
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}",
                headers={
                    "Content-Type": "application/json"
                },
                json={
                    "contents": [{
                        "parts": [{
                            "text": prompt
                        }]
                    }],
                    "generationConfig": {
                        "temperature": 0.3,
                        "maxOutputTokens": 2000
                    }
                },
                timeout=60
            )
            response.raise_for_status()
            content = response.json()['candidates'][0]['content']['parts'][0]['text'].strip()

            # 解析 [0] 译文\n[1] 译文...
            translations = {}
            lines = content.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('[') and '] ' in line:
                    try:
                        idx_str = line[1:line.index(']')]
                        trans_text = line[line.index('] ') + 2:]
                        translations[int(idx_str)] = trans_text
                    except:
                        continue

            # 按顺序返回
            result = []
            for i in range(len(texts)):
                if i in translations:
                    result.append(translations[i])
                else:
                    result.append(texts[i])  # fallback
            return result

        except Exception as e:
            print(f"API 调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
            time.sleep(2 ** attempt)
    raise RuntimeError("Gemini API 调用多次失败")

def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_cache(cache):
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

class TranslationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ERA 翻译工具")
        self.root.geometry("900x700")
        
        # 变量
        self.folder_path = tk.StringVar()
        self.api_provider = tk.StringVar(value="DeepSeek")
        self.api_key = tk.StringVar()
        self.model_name = tk.StringVar(value="deepseek-chat")  # 默认模型
        self.batch_size = tk.IntVar(value=BATCH_SIZE)
        self.max_workers = tk.IntVar(value=MAX_WORKERS)  # 最大并发数
        self.overwrite = tk.BooleanVar(value=True)
        self.is_translating = False
        self.log_lock = threading.Lock()
        self.file_results_lock = threading.Lock()  # 文件结果锁
        
        # 高级设置变量
        self.custom_prompt = tk.StringVar()
        self.api_delay = tk.DoubleVar(value=0.5)  # API 请求间隔（秒）
        
        # 加载保存的配置
        self.load_config()
        
        self.create_widgets()
        
        # 关闭窗口时的处理
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def create_widgets(self):
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(7, weight=1)  # 日志区域所在行，支持拉伸
        
        # 第 1 行：文件夹选择
        ttk.Label(main_frame, text="目标文件夹:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(main_frame, textvariable=self.folder_path, width=50).grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5)
        ttk.Button(main_frame, text="浏览...", command=self.browse_folder).grid(row=0, column=2)
        
        # 第 2 行：API 提供商选择
        ttk.Label(main_frame, text="API 提供商:").grid(row=1, column=0, sticky=tk.W, pady=5)
        api_frame = ttk.Frame(main_frame)
        api_frame.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=5)
        ttk.Radiobutton(api_frame, text="DeepSeek", variable=self.api_provider, value="DeepSeek", 
                       command=self.toggle_api_provider).pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(api_frame, text="Google Gemini", variable=self.api_provider, value="Gemini", 
                       command=self.toggle_api_provider).pack(side=tk.LEFT, padx=5)
        
        # 第 2.5 行：模型名称输入
        ttk.Label(main_frame, text="模型名称:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.model_entry = ttk.Entry(main_frame, textvariable=self.model_name, width=50)
        self.model_entry.grid(row=2, column=1, sticky=(tk.W, tk.E), padx=5)
        
        # 第 4 行：API Key 输入
        ttk.Label(main_frame, text="API Key:").grid(row=4, column=0, sticky=tk.W, pady=5)
        self.api_key_entry = ttk.Entry(main_frame, textvariable=self.api_key, width=50, show="*")
        self.api_key_entry.grid(row=4, column=1, sticky=(tk.W, tk.E), padx=5)
        ttk.Button(main_frame, text="显示/隐藏", command=self.toggle_api_key_visibility).grid(row=4, column=2)
        
        # 第 5 行：每次翻译的句子数
        ttk.Label(main_frame, text="每次翻译的句子数:").grid(row=5, column=0, sticky=tk.W, pady=5)
        ttk.Spinbox(main_frame, from_=1, to=100, textvariable=self.batch_size, width=10).grid(row=5, column=1, sticky=tk.W, padx=5)
        
        # 第 6 行：并发线程数
        ttk.Label(main_frame, text="并发线程数:").grid(row=6, column=0, sticky=tk.W, pady=5)
        ttk.Spinbox(main_frame, from_=1, to=10, textvariable=self.max_workers, width=10).grid(row=6, column=1, sticky=tk.W, padx=5)
        
        # 第 7 行：日志区域
        ttk.Label(main_frame, text="翻译日志:").grid(row=7, column=0, sticky=tk.NW, pady=5)
        self.log_text = scrolledtext.ScrolledText(main_frame, height=30, width=80, wrap=tk.WORD)
        self.log_text.grid(row=7, column=1, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        # 第 8 行：状态标签
        self.status_label = ttk.Label(main_frame, text="就绪", foreground="green")
        self.status_label.grid(row=8, column=1, sticky=tk.W, padx=5, pady=10)
        
        # 第 9 行：按钮
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=9, column=1, sticky=tk.E, pady=10)
        self.start_button = ttk.Button(button_frame, text="开始翻译", command=self.start_translation)
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        # 高级设置按钮
        ttk.Button(button_frame, text="高级设置", command=self.open_advanced_settings).pack(side=tk.LEFT, padx=5)
    
    def toggle_api_provider(self):
        """切换 API 提供商时更新默认模型名称"""
        if self.api_provider.get() == "DeepSeek":
            self.model_name.set("deepseek-chat")
        else:  # Gemini
            self.model_name.set("gemini-2.0-flash")
    
    def toggle_api_key_visibility(self):
        """切换 API Key 显示/隐藏"""
        if self.api_key_entry.cget('show') == '*':
            self.api_key_entry.config(show='')
        else:
            self.api_key_entry.config(show='*')
    
    def open_advanced_settings(self):
        """打开高级设置对话框"""
        dialog = tk.Toplevel(self.root)
        dialog.title("高级设置")
        dialog.geometry("600x600")
        dialog.transient(self.root)
        dialog.grab_set()
        
        # 主框架
        main_frame = ttk.Frame(dialog, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        
        # 提示词设置
        ttk.Label(main_frame, text="自定义提示词:", font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=0, sticky=tk.W, pady=5)
        
        prompt_text = tk.Text(main_frame, height=15, width=70, wrap=tk.WORD)
        prompt_text.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)
        custom = self.custom_prompt.get()
        if not custom.strip():
            custom = (
                "你是一个专业的日语到中文游戏本地化翻译员。\n"
                "请仅返回翻译结果，不要解释，不要添加额外内容。\n"
                "保持语气符合成人向视觉小说风格，用词自然流畅。"
            )
        prompt_text.insert(tk.END, custom)
        
        
        # API 延迟设置
        ttk.Label(main_frame, text="API 请求间隔 (秒):", font=('TkDefaultFont', 10, 'bold')).grid(row=3, column=0, sticky=tk.W, pady=(20, 5))
        
        delay_frame = ttk.Frame(main_frame)
        delay_frame.grid(row=4, column=0, sticky=tk.W, pady=5)
        
        delay_spinbox = ttk.Spinbox(delay_frame, from_=0.0, to=10.0, increment=0.1, 
                                    textvariable=self.api_delay, width=10)
        delay_spinbox.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(delay_frame, text="建议值：0.3-1.0 秒，避免触发 API 限流", 
                 foreground="gray").pack(side=tk.LEFT, padx=10)
        
        # 按钮
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=5, column=0, sticky=tk.E, pady=20)
        
        def save_and_close():
            self.custom_prompt.set(prompt_text.get("1.0", tk.END).strip())
            dialog.destroy()
        
        ttk.Button(button_frame, text="保存", command=save_and_close).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="取消", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
    
    def browse_folder(self):
        """浏览选择文件夹"""
        folder = filedialog.askdirectory()
        if folder:
            self.folder_path.set(folder)
    
    def log(self, message):
        """线程安全的日志写入"""
        with self.log_lock:
            timestamp = time.strftime("%H:%M:%S")
            self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
            self.log_text.see(tk.END)
            self.root.update_idletasks()
    
    def load_config(self):
        """加载保存的配置"""
        config_file = "gui_config.json"
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    self.api_key.set(config.get('api_key', ''))
                    self.api_provider.set(config.get('api_provider', 'DeepSeek'))
                    self.model_name.set(config.get('model_name', 'deepseek-chat'))
                    self.batch_size.set(config.get('batch_size', BATCH_SIZE))
                    self.max_workers.set(config.get('max_workers', MAX_WORKERS))
                    # 加载高级设置
                    custom_prompt = config.get('custom_prompt', '')
                    if custom_prompt:
                        self.custom_prompt.set(custom_prompt)
                    api_delay = config.get('api_delay', 0.5)
                    if api_delay > 0:
                        self.api_delay.set(api_delay)
            except Exception as e:
                # 配置文件不存在或读取失败，使用默认值
                pass
    
    def save_config(self):
        """保存配置"""
        config_file = "gui_config.json"
        config = {
            'api_key': self.api_key.get(),
            'api_provider': self.api_provider.get(),
            'model_name': self.model_name.get(),
            'batch_size': self.batch_size.get(),
            'max_workers': self.max_workers.get(),
            'custom_prompt': self.custom_prompt.get(),
            'api_delay': self.api_delay.get()
        }
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
    
    def on_closing(self):
        """关闭窗口时的处理"""
        # 关闭前自动保存配置
        self.save_config()
        
        if self.is_translating:
            if messagebox.askokcancel("确认", "翻译正在进行中，确定要退出吗？"):
                self.is_translating = False
                self.root.destroy()
        else:
            self.root.destroy()
    
    def start_translation(self):
        """开始翻译"""
        if not self.folder_path.get():
            messagebox.showerror("错误", "请选择目标文件夹！")
            return
        
        if not self.api_key.get():
            messagebox.showerror("错误", "请输入 API Key！")
            return
        
        if not os.path.isdir(self.folder_path.get()):
            messagebox.showerror("错误", "指定的路径不是有效文件夹！")
            return
        
        if self.is_translating:
            messagebox.showwarning("警告", "翻译正在进行中！")
            return
        
        # 禁用开始按钮
        self.start_button.config(state='disabled')
        self.is_translating = True
        self.status_label.config(text="翻译进行中...", foreground="blue")
        
        # 在新线程中执行翻译
        thread = threading.Thread(target=self.translation_worker)
        thread.daemon = True
        thread.start()
    
    def translation_worker(self):
        """翻译工作线程"""
        try:
            folder_path = self.folder_path.get()
            api_key = self.api_key.get()
            provider = self.api_provider.get()
            batch_size = self.batch_size.get()
            
            self.log("开始翻译任务")
            
            # 加载缓存
            cache = load_cache()
            new_cache_entries = {}
            
            # 第一步：扫描所有 .erb 文件
            self.log("正在扫描 .erb 文件...")
            
            erb_files_found = []
            for root, _, files in os.walk(folder_path):
                if not self.is_translating:
                    break
                    
                for f in files:
                    if f.lower().endswith(".erb"):
                        erb_files_found.append(os.path.join(root, f))
            
            self.log(f"找到 {len(erb_files_found)} 个 .erb 文件")
            
            # 使用 ThreadPoolExecutor 并行处理所有文件
            max_workers = min(self.max_workers.get(), len(erb_files_found)) if erb_files_found else self.max_workers.get()
            
            file_lines_dict = {}
            translation_tasks = defaultdict(list)
            files_processed = 0
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 提交所有文件处理任务
                future_to_path = {executor.submit(self.process_single_file, path): path 
                                 for path in erb_files_found}
                
                # 收集结果
                for future in as_completed(future_to_path):
                    if not self.is_translating:
                        break
                    
                    path = future_to_path[future]
                    try:
                        file_lines, tasks = future.result()
                        if file_lines and tasks:
                            with self.file_results_lock:
                                file_lines_dict.update(file_lines)
                                for task in tasks:
                                    file_path, line_idx, prefix, placeholders, cleaned = task
                                    translation_tasks[cleaned].append((file_path, line_idx, prefix, placeholders))
                                files_processed += 1
                    except Exception as e:
                        self.safe_log(f"处理文件失败 {os.path.basename(path)}: {e}")
            
            self.log(f"已扫描 {files_processed} 个文件，发现 {sum(len(v) for v in translation_tasks)} 处待翻译内容。")
            
            if not translation_tasks:
                self.root.after(0, lambda: messagebox.showinfo("完成", "未找到需要翻译的日语文本。"))
                return
            
            unique_count = len(translation_tasks)
            self.log(f"共发现 {unique_count} 条唯一待翻译文本。")
            
            # 第二步：过滤已缓存的
            texts_to_translate = []
            for ja in translation_tasks:
                if ja in cache:
                    continue
                texts_to_translate.append(ja)
            
            new_count = len(texts_to_translate)
            total_tasks = sum(len(v) for v in translation_tasks.values())
            self.log(f"需要翻译的文本行数：{total_tasks} (去重后：{new_count})")
            
            # 第三步：分批翻译（使用多线程并发调用 API）
            if texts_to_translate and self.is_translating:
                api_func = call_deepseek_api if provider == "DeepSeek" else call_gemini_api
                model_name = self.model_name.get()
                
                # 创建所有批次
                batches = []
                for i in range(0, len(texts_to_translate), batch_size):
                    batch = texts_to_translate[i:i+batch_size]
                    batches.append((i//batch_size, batch))
                
                total_batches = len(batches)
                self.log(f"共 {total_batches} 个翻译批次，使用 {max_workers} 个线程并发翻译...")
                
                # 使用线程池并发翻译
                new_cache_entries = {}
                
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    def translate_batch(batch_num, batch):
                        try:
                            self.safe_log(f"翻译第 {batch_num + 1}/{total_batches} 批（{len(batch)} 句）")
                            
                            # 根据提供商选择 API 函数
                            if provider == "DeepSeek":
                                results = call_deepseek_api(batch, api_key, model_name, 
                                                           custom_prompt=self.custom_prompt.get())
                            else:
                                results = call_gemini_api(batch, api_key, model_name,
                                                         custom_prompt=self.custom_prompt.get())
                            
                            # 使用用户设置的延迟
                            time.sleep(self.api_delay.get())
                            return dict(zip(batch, results))
                        except Exception as e:
                            self.safe_log(f"批次翻译失败：{e}")
                            return {}
                    
                    # 提交所有翻译任务
                    futures = [executor.submit(translate_batch, batch_num, batch) 
                              for batch_num, batch in batches]
                    
                    # 收集结果
                    for future in as_completed(futures):
                        if not self.is_translating:
                            break
                        try:
                            results = future.result()
                            new_cache_entries.update(results)
                        except:
                            pass
                
                # 合并缓存
                if new_cache_entries:
                    cache.update(new_cache_entries)
                    save_cache(cache)
            
            # 第四步：写回文件（如果用户取消，仍会保存已翻译的内容）
            if self.is_translating or new_cache_entries:
                self.log("正在写回文件...")
                
                for ja_clean, tasks in translation_tasks.items():
                    zh_clean = cache.get(ja_clean, ja_clean)
                    for (path, line_idx, prefix, placeholders) in tasks:
                        restored_zh = restore_placeholders(zh_clean, placeholders)
                        new_line = prefix + restored_zh + "\n"
                        file_lines_dict[path][line_idx] = new_line
                
                # 第五步：保存文件
                saved_count = 0
                for path, lines in file_lines_dict.items():
                    with open(path, "w", encoding="utf-8") as fp:
                        fp.writelines(lines)
                    saved_count += 1
                
                self.log(f"已保存 {saved_count} 个文件。")
                
                if self.is_translating:
                    self.log("所有文件翻译完成！")
                    
                    # 翻译完成后删除缓存
                    if os.path.exists(CACHE_FILE):
                        try:
                            os.remove(CACHE_FILE)
                        except Exception as e:
                            self.log(f"删除缓存失败：{e}")
                    
                    self.root.after(0, lambda: messagebox.showinfo("完成", "翻译完成！"))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("错误", f"翻译过程中发生错误：{e}"))
        
        finally:
            self.is_translating = False
            self.root.after(0, self.stop_progress)
    
    def stop_progress(self):
        """停止翻译状态"""
        self.status_label.config(text="就绪", foreground="green")
        self.start_button.config(state='normal')

    def process_single_file(self, path):
        """处理单个文件：读取、提取日文（线程安全）"""
        f = os.path.basename(path)
        lines = None
        
        # 尝试多种编码格式读取文件
        encodings_to_try = ['utf-8', 'utf-8-sig', 'gbk', 'shift-jis', 'cp936']
        for encoding in encodings_to_try:
            try:
                with open(path, "r", encoding=encoding) as fp:
                    lines = fp.readlines()
                self.safe_log(f"{f} (编码：{encoding}, {len(lines)} 行)")
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                self.safe_log(f"  读取失败 {f}: {e}")
                return None, None
        
        if lines is None:
            return None, None
        
        file_lines = {path: lines}
        translation_tasks = []
        found_count = 0
        japanese_count = 0
        
        for i, line in enumerate(lines):
            # 使用更灵活的正则表达式，支持行首有空格/制表符
            match = re.search(r'^(\s*)(PRINTFORML\s+)(.*)', line)
            if match:
                indent = match.group(1)  # 行首缩进
                prefix = match.group(2)  # PRINTFORML 及后续空白
                content = match.group(3).rstrip('\n')  # 实际内容
                cleaned, placeholders = extract_placeholders(content)
                
                if contains_japanese(cleaned):
                    # 保存完整的行前缀（包括缩进和 PRINTFORML）
                    full_prefix = indent + prefix
                    translation_tasks.append((path, i, full_prefix, placeholders, cleaned))
                    japanese_count += 1
        
        if found_count > 3:
            self.safe_log(f"    ... 共找到 {found_count} 条 PRINTFORML")
        return file_lines, translation_tasks
    
    def safe_log(self, message):
        """线程安全的日志写入（供工作线程使用）"""
        with self.log_lock:
            timestamp = time.strftime("%H:%M:%S")
            self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
            self.log_text.see(tk.END)
            self.root.update_idletasks()

def main():
    root = tk.Tk()
    app = TranslationGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()