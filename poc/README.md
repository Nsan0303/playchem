# 技術検証（フェーズ0）

映像・音声から行動特性を観測できるかを、製品を作る前に確かめるためのスクリプトです。ここにあるのは使い捨ての計測用コードで、製品コードではありません。

## 検証項目と対応スクリプト

| # | 検証項目 | スクリプト | 状態 |
| --- | --- | --- | --- |
| 0-1 | 録画の確認（本人マイクが別トラックか） | `probe.py` | 作成済み・未実行 |
| 0-2 | フレーム抽出（固定間隔とシーン検出の比較） | `extract_frames.py` | 作成済み・未実行 |
| 0-3 | 文字起こし（Whisper のモデル別の速度・精度） | `transcribe.py` | 作成済み・未実行 |
| 0-4 | 映像からの観測（ローカル視覚モデル） | — | 未着手（0-2 の結果を見て作る） |
| 0-5 | 発話の分類（報告・提案・指示・雑談など） | — | 未着手（0-3 の結果を見て作る） |
| 0-6 | スコアと信頼度の試算 | — | 未着手 |
| 0-7 | 10時間分の処理時間の見積もり | 各スクリプトの `estimate_per_10h` | 0-2・0-3 で一部計測 |

## 準備（Windows、RTX 4060 Ti）

1. FFmpeg を入れて `ffmpeg` と `ffprobe` にパスを通す（例: `winget install Gyan.FFmpeg`）。
2. Python 3.11 以上で仮想環境を作り、依存を入れる。

   ```powershell
   cd poc
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. GPU で Whisper を動かすには、faster-whisper が使う CUDA 12 と cuDNN 9 のライブラリが必要です。入っていない場合は次で入れます。

   ```powershell
   pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
   ```

   うまく動かないときは、まず `--device cpu` で動作を確認してください。

## 素材

- OW2 クイックプレイの録画（OBS など）を数本。本人マイクは別の音声トラックで録る。
- 検証に使うのは本人の録画だけ。通話相手の声が入ったトラックは読み込まない。
- 録画と結果（`results/`）はリポジトリに入れない（`.gitignore` 済み）。

## 実行例

```powershell
# 0-1: トラック構成を確認（本人マイクの audio_index を調べる）
python probe.py D:\recordings\ow2_qp_01.mkv

# 0-2: 固定間隔（2秒ごと）とシーン検出を比べる
python extract_frames.py D:\recordings\ow2_qp_01.mkv --method interval --every 2 --out results\frames_interval_2s
python extract_frames.py D:\recordings\ow2_qp_01.mkv --method scene --threshold 0.35 --out results\frames_scene_035

# 0-3: モデルを変えて速度と精度を比べる（まず10分だけ）
python transcribe.py D:\recordings\ow2_qp_01.mkv --mic-track 1 --model large-v3 --duration 600 --out results\asr_large-v3
python transcribe.py D:\recordings\ow2_qp_01.mkv --mic-track 1 --model small --duration 600 --out results\asr_small
```

各フォルダの `report.json` に、枚数・容量・処理時間と、10時間あたりの見積もり（`estimate_per_10h`）が入ります。精度を測るときは、同じ区間を手で書き起こしたテキストを `--reference` に渡すと文字誤り率（CER）が出ます。

## 判定（フェーズ0の終わり）

どの指標を映像・音声で観測できるかを確定し、「指標 × 観測源」の採否表にまとめます。観測できない指標は、自己申告のみ、または「判定不可」として扱います。
