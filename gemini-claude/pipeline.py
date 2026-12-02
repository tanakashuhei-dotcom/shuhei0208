"""Gemini と Claude を API で連携させる最小サンプル。

流れ:
  1. Gemini: 入力ファイル(長文/CSV など)を読んで要点を抽出
  2. Claude: Gemini の抽出結果を受け取り、レポートに仕上げる
  3. (任意) --review: Gemini が Claude の出力をレビュー

使い方:
  pip install -r requirements.txt
  export GEMINI_API_KEY=...      # https://aistudio.google.com/apikey
  export ANTHROPIC_API_KEY=...   # https://console.anthropic.com/
  python pipeline.py ../JANリスト.csv "このデータの傾向を要約して" --review
"""
import argparse
import os
import sys
from pathlib import Path

import anthropic
from google import genai

# モデル名は環境変数で差し替え可能(最新IDは各社ドキュメントで確認してください)
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")


def ask_gemini(prompt: str) -> str:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    res = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return res.text


def ask_claude(prompt: str) -> str:
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY を自動で読む
    msg = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="解析したいテキスト/CSVファイル")
    ap.add_argument("task", help="やってほしいこと")
    ap.add_argument("--review", action="store_true", help="Geminiに最終レビューもさせる")
    args = ap.parse_args()

    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        if key not in os.environ:
            sys.exit(f"環境変数 {key} が未設定です")

    data = Path(args.file).read_text(encoding="utf-8")

    print("[1/2] Gemini: 要点抽出中...", file=sys.stderr)
    extracted = ask_gemini(
        f"次のデータを読み、依頼に必要な事実・数値・傾向を箇条書きで抽出してください。\n"
        f"依頼: {args.task}\n\n--- データ ---\n{data}"
    )

    print("[2/2] Claude: レポート作成中...", file=sys.stderr)
    report = ask_claude(
        f"以下は別のAIがデータから抽出した要点です。これを元に依頼に答えるレポートを日本語で作成してください。\n"
        f"依頼: {args.task}\n\n--- 抽出結果 ---\n{extracted}"
    )

    if args.review:
        print("[+] Gemini: レビュー中...", file=sys.stderr)
        review = ask_gemini(
            f"次のレポートを、元データと照らして事実誤り・抜けがないか簡潔にレビューしてください。\n\n"
            f"--- レポート ---\n{report}\n\n--- 元データ ---\n{data}"
        )
        report += f"\n\n---\n## Geminiレビュー\n{review}"

    print(report)


if __name__ == "__main__":
    main()
