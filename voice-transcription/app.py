# -*- coding: utf-8 -*-
"""精神科クリニック向け 音声文字起こしツール。

すべての音声処理はローカルの faster-whisper で行い、患者の音声データを
外部に送信しません（医療プライバシーのため）。カルテ整形を有効にしたときのみ、
文字起こし済みの「テキスト」を Claude API に送信します。
"""

import os
import queue
import threading
import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

from medical_dict import INITIAL_PROMPT, KARTE_SYSTEM_PROMPT

SAMPLE_RATE = 16000  # Whisper は 16kHz モノラルを前提にしている
KARTE_MODEL = "claude-haiku-4-5"
AVAILABLE_MODELS = ["large-v3", "medium"]


class Transcriber:
    """faster-whisper のモデル読み込みと文字起こしを担当する。"""

    def __init__(self):
        self._model = None
        self._model_name = None

    def ensure_model(self, model_name, log):
        """モデルが未読み込み、または別モデルが指定されたら読み込む。"""
        if self._model is not None and self._model_name == model_name:
            return
        from faster_whisper import WhisperModel

        # GPU が使えれば float16、なければ CPU の int8 で動かす。
        try:
            log(f"モデル {model_name} を読み込み中（GPU を試行）...")
            model = WhisperModel(model_name, device="cuda", compute_type="float16")
        except Exception:
            log(f"モデル {model_name} を読み込み中（CPU・int8）...")
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
        self._model = model
        self._model_name = model_name
        log("モデルの読み込みが完了しました。")

    def transcribe(self, audio, on_progress):
        """audio はファイルパス（str）または float32 の numpy 配列。"""
        segments, info = self._model.transcribe(
            audio,
            language="ja",
            initial_prompt=INITIAL_PROMPT,
            beam_size=5,
            vad_filter=True,
        )
        duration = info.duration or 0
        parts = []
        for seg in segments:
            parts.append(seg.text)
            if duration > 0:
                pct = min(100, int(seg.end / duration * 100))
                on_progress(pct)
        on_progress(100)
        return "".join(parts).strip()


class Recorder:
    """マイク録音を担当する。開始でストリームを開き、停止で numpy 配列を返す。"""

    def __init__(self):
        self._stream = None
        self._frames = []

    def start(self):
        import sounddevice as sd

        self._frames = []
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, indata, frames, time_info, status):
        self._frames.append(indata.copy())

    def stop(self):
        import numpy as np

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._frames:
            return None
        return np.concatenate(self._frames, axis=0).flatten()


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("精神科クリニック 音声文字起こしツール")
        self.root.geometry("820x680")

        self.transcriber = Transcriber()
        self.recorder = Recorder()
        self.msg_queue = queue.Queue()

        self.is_recording = False
        self.is_busy = False
        self.recorded_audio = None  # 直近の録音（numpy 配列）
        self.loaded_file = None     # 直近に読み込んだ音声ファイルのパス

        self._build_ui()
        self._refresh_api_status()
        self.root.after(100, self._poll_queue)

    # ---------- UI 構築 ----------
    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="モデル:").pack(side="left")
        self.model_var = tk.StringVar(value=AVAILABLE_MODELS[0])
        model_box = ttk.Combobox(
            top, textvariable=self.model_var, values=AVAILABLE_MODELS,
            state="readonly", width=10,
        )
        model_box.pack(side="left", padx=(4, 16))

        self.auto_karte_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top, text="文字起こし後に自動でカルテ整形する",
            variable=self.auto_karte_var,
        ).pack(side="left")

        self.api_status_label = ttk.Label(top, text="")
        self.api_status_label.pack(side="right")

        # 操作ボタン
        btns = ttk.Frame(self.root)
        btns.pack(fill="x", **pad)

        self.rec_btn = ttk.Button(btns, text="● 録音開始", command=self.on_start_recording)
        self.rec_btn.pack(side="left")

        self.stop_btn = ttk.Button(btns, text="■ 録音停止", command=self.on_stop_recording, state="disabled")
        self.stop_btn.pack(side="left", padx=(6, 16))

        self.file_btn = ttk.Button(btns, text="音声ファイルを開く", command=self.on_open_file)
        self.file_btn.pack(side="left")

        self.karte_btn = ttk.Button(btns, text="カルテ整形", command=self.on_format_karte)
        self.karte_btn.pack(side="left", padx=(16, 0))

        # 進捗表示
        prog = ttk.Frame(self.root)
        prog.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self.progress.pack(fill="x", side="left", expand=True)
        self.status_label = ttk.Label(prog, text="準備完了")
        self.status_label.pack(side="left", padx=(8, 0))

        # テキスト表示
        self.text = scrolledtext.ScrolledText(self.root, wrap="word", font=("", 11))
        self.text.pack(fill="both", expand=True, **pad)

        # 下部ボタン
        bottom = ttk.Frame(self.root)
        bottom.pack(fill="x", **pad)
        ttk.Button(bottom, text="クリップボードにコピー", command=self.on_copy).pack(side="left")
        ttk.Button(bottom, text="テキストファイルに保存", command=self.on_save).pack(side="left", padx=(6, 0))
        ttk.Button(bottom, text="クリア", command=self.on_clear).pack(side="right")

    # ---------- スレッド → UI 通信 ----------
    def post(self, kind, payload=None):
        self.msg_queue.put((kind, payload))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                self._handle_message(kind, payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _handle_message(self, kind, payload):
        if kind == "status":
            self.status_label.config(text=payload)
        elif kind == "progress":
            self.progress.config(mode="determinate")
            self.progress["value"] = payload
        elif kind == "progress_indeterminate":
            self.progress.config(mode="indeterminate")
            self.progress.start(12)
        elif kind == "progress_stop":
            self.progress.stop()
            self.progress.config(mode="determinate")
            self.progress["value"] = 0
        elif kind == "set_text":
            self.text.delete("1.0", "end")
            self.text.insert("1.0", payload)
        elif kind == "error":
            self.status_label.config(text="エラー")
            messagebox.showerror("エラー", payload)
        elif kind == "busy":
            self._set_busy(payload)
        elif kind == "auto_karte":
            # 文字起こし完了後、設定に応じて自動整形する。
            if self.auto_karte_var.get():
                self.on_format_karte()

    def _set_busy(self, busy):
        self.is_busy = busy
        state = "disabled" if busy else "normal"
        self.file_btn.config(state=state)
        self.karte_btn.config(state=state)
        if not self.is_recording:
            self.rec_btn.config(state=state)

    # ---------- 録音 ----------
    def on_start_recording(self):
        if self.is_busy:
            return
        try:
            self.recorder.start()
        except ImportError:
            messagebox.showerror("エラー", "録音には sounddevice が必要です。\nセットアップ手順（README）に従ってインストールしてください。")
            return
        except Exception as e:
            messagebox.showerror("録音エラー", f"マイクを開始できませんでした。\n{e}")
            return
        self.is_recording = True
        self.rec_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.file_btn.config(state="disabled")
        self.status_label.config(text="録音中...")

    def on_stop_recording(self):
        if not self.is_recording:
            return
        audio = self.recorder.stop()
        self.is_recording = False
        self.stop_btn.config(state="disabled")
        self.rec_btn.config(state="normal")
        self.file_btn.config(state="normal")
        if audio is None or len(audio) == 0:
            self.status_label.config(text="録音データがありません")
            return
        self.recorded_audio = audio
        self.loaded_file = None
        self._start_transcription(audio)

    # ---------- ファイル ----------
    def on_open_file(self):
        if self.is_busy:
            return
        path = filedialog.askopenfilename(
            title="音声ファイルを選択",
            filetypes=[
                ("音声ファイル", "*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.mp4"),
                ("すべてのファイル", "*.*"),
            ],
        )
        if not path:
            return
        self.loaded_file = path
        self.recorded_audio = None
        self._start_transcription(path)

    # ---------- 文字起こし ----------
    def _start_transcription(self, audio):
        self.post("busy", True)
        self.post("progress_indeterminate")
        model_name = self.model_var.get()
        threading.Thread(
            target=self._transcribe_worker, args=(audio, model_name), daemon=True
        ).start()

    def _transcribe_worker(self, audio, model_name):
        success = False
        try:
            self.transcriber.ensure_model(
                model_name, lambda m: self.post("status", m)
            )
            self.post("status", "文字起こし中...")
            self.post("progress", 0)

            def on_progress(pct):
                self.post("progress", pct)

            text = self.transcriber.transcribe(audio, on_progress)
            self.post("set_text", text)
            self.post("status", "文字起こし完了")
            success = True
        except ImportError:
            self.post("error", "faster-whisper がインストールされていません。\nセットアップ手順（README）に従ってください。")
        except Exception as e:
            self.post("error", f"文字起こしに失敗しました。\n{e}")
        finally:
            self.post("progress_stop")
            self.post("busy", False)
        # busy 解除を先にキューへ流してから自動整形を依頼する
        # （on_format_karte は is_busy=True のとき何もしないため、順序が重要）
        if success:
            self.post("auto_karte")

    # ---------- カルテ整形 ----------
    def on_format_karte(self):
        if self.is_busy:
            return
        transcript = self.text.get("1.0", "end").strip()
        if not transcript:
            messagebox.showinfo("カルテ整形", "整形するテキストがありません。")
            return
        if not os.environ.get("ANTHROPIC_API_KEY"):
            messagebox.showerror(
                "カルテ整形",
                "環境変数 ANTHROPIC_API_KEY が設定されていません。\nセットアップ手順（README）に従って設定してください。",
            )
            return
        self.post("busy", True)
        self.post("progress_indeterminate")
        self.post("status", "カルテ整形中（Claude）...")
        threading.Thread(
            target=self._karte_worker, args=(transcript,), daemon=True
        ).start()

    def _karte_worker(self, transcript):
        try:
            import anthropic

            client = anthropic.Anthropic()
            resp = client.messages.create(
                model=KARTE_MODEL,
                max_tokens=4000,
                system=KARTE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": transcript}],
            )
            formatted = "".join(
                block.text for block in resp.content if getattr(block, "type", "") == "text"
            ).strip()
            self.post("set_text", formatted)
            self.post("status", "カルテ整形完了")
        except ImportError:
            self.post("error", "anthropic ライブラリがインストールされていません。\nセットアップ手順（README）に従ってください。")
        except Exception as e:
            self.post("error", f"カルテ整形に失敗しました。\n{e}")
        finally:
            self.post("progress_stop")
            self.post("busy", False)

    # ---------- 出力 ----------
    def on_copy(self):
        text = self.text.get("1.0", "end").rstrip("\n")
        if not text:
            return
        try:
            import pyperclip

            pyperclip.copy(text)
        except Exception:
            # pyperclip が無い環境では tkinter のクリップボードを使う。
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        self.status_label.config(text="クリップボードにコピーしました")

    def on_save(self):
        text = self.text.get("1.0", "end").rstrip("\n")
        if not text:
            return
        default_name = "karte_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt"
        path = filedialog.asksaveasfilename(
            title="保存先を選択",
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("テキストファイル", "*.txt")],
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        self.status_label.config(text=f"保存しました: {os.path.basename(path)}")

    def on_clear(self):
        if self.is_busy:
            return
        self.text.delete("1.0", "end")
        self.recorded_audio = None
        self.loaded_file = None
        self.status_label.config(text="準備完了")

    # ---------- API キー状態 ----------
    def _refresh_api_status(self):
        if os.environ.get("ANTHROPIC_API_KEY"):
            self.api_status_label.config(text="APIキー: 設定済み", foreground="green")
        else:
            self.api_status_label.config(text="APIキー: 未設定", foreground="gray")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
