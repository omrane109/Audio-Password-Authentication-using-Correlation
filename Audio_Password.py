/*- Authentication using Audio Password Verification by Om Deepak Rane -*/

import matplotlib.pyplot as plt
import os
import csv
import time
import queue
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, filtfilt, correlate
from dataclasses import dataclass
from typing import Tuple, List, Optional
# ------------------------
# Config
# ------------------------
SAMPLE_RATE = 16000 # 16 kHz telephony-grade
CHANNELS = 1
BANDPASS = (300, 3400) # Hz, voice band
FILTER_ORDER = 6
DEFAULT_DURATION = 3.0 # seconds to record per pass
DEFAULT_THRESHOLD = 0.90
# ------------------------
# Utilities
# ------------------------
def butter_bandpass(lowcut, highcut, fs, order=6):
 nyq = 0.5 * fs
 b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
 return b, a
def bandpass_filter(x: np.ndarray, fs: int = SAMPLE_RATE,
 low: float = BANDPASS[0], high: float = BANDPASS[1],
 order: int = FILTER_ORDER) -> np.ndarray:
 if x.ndim > 1:

 x = x[:, 0]
 b, a = butter_bandpass(low, high, fs, order=order)
 return filtfilt(b, a, x)
def zscore(x: np.ndarray) -> np.ndarray:
 x = x.astype(np.float64)
 x = x - np.mean(x)
 std = np.std(x) + 1e-12
 return x / std
def time_align_by_xcorr(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
 """
 Align y to x using cross-correlation. Returns aligned (x_seg, y_aligned_seg, lag_samples).
 """
 # Make same length for correlation speed, keep originals for segmentation
 n = max(len(x), len(y))
 x0 = np.pad(x, (0, n - len(x)))
 y0 = np.pad(y, (0, n - len(y)))
 c = correlate(y0, x0, mode='full') # where y is slid over x
 lag = np.argmax(c) - (len(x0) - 1) # lag > 0 => y lags x
 if lag >= 0:
 # Trim starts so they overlap
 y_al = y[lag:]
 x_al = x[:len(y_al)]
 else:
 x_al = x[-lag:]
 y_al = y[:len(x_al)]
 L = min(len(x_al), len(y_al))
 return x_al[:L], y_al[:L], lag
def pearson_r(x: np.ndarray, y: np.ndarray) -> float:

 if len(x) == 0 or len(y) == 0:
 return 0.0
 X = zscore(x)
 Y = zscore(y)
 return float(np.clip(np.corrcoef(X, Y)[0, 1], -1.0, 1.0))
def play_audio(x: np.ndarray, fs: int = SAMPLE_RATE):
 sd.play(x, fs)
 sd.wait()
# ------------------------
# Plotting
# ------------------------
def plot_signals(stored_file: str, test_file: str, r_value: float, decision: bool):
 x, fsx = load_wav(stored_file)
 y, fsy = load_wav(test_file)
 t1 = np.linspace(0, len(x) / fsx, len(x))
 t2 = np.linspace(0, len(y) / fsy, len(y))
 plt.figure(figsize=(10, 5))
 plt.suptitle(f"Authentication {'Successful ' if decision else 'Failed '} | Correlation:
{r_value:.4f}")
 plt.subplot(2, 1, 1)
 plt.plot(t1, x, color="steelblue")
 plt.title("Stored Audio Signal")
 plt.xlabel("Time (s)")
 plt.ylabel("Amplitude")
 plt.subplot(2, 1, 2)
 plt.plot(t2, y, color="red")
 plt.title("Test Audio Signal")

plt.xlabel("Time (s)")
 plt.ylabel("Amplitude")
 plt.tight_layout(rect=[0, 0, 1, 0.95])
 plt.show()
# ------------------------
# Recording
# ------------------------
def record_audio(duration: float = DEFAULT_DURATION,
 fs: int = SAMPLE_RATE,
 channels: int = CHANNELS) -> np.ndarray:
 print(f"Recording {duration:.1f}s at {fs} Hz… Speak now.")
 audio = sd.rec(int(duration * fs), samplerate=fs, channels=channels, dtype='float32')
 sd.wait()
 print("Done.")
 return audio.squeeze()
def save_wav(path: str, x: np.ndarray, fs: int = SAMPLE_RATE):
 os.makedirs(os.path.dirname(path), exist_ok=True)
 sf.write(path, x, fs)
def load_wav(path: str) -> Tuple[np.ndarray, int]:
 x, fs = sf.read(path, always_2d=False)
 if x.ndim > 1:
 x = x[:, 0]
 return x.astype(np.float64), fs
# ------------------------
# Core auth pipeline
# ------------------------
@dataclass
class AuthResult:
 r: float

decision: bool
 threshold: float
 lag_samples: int
def authenticate(stored_wav: str,
 test_wav: str,
 threshold: float = DEFAULT_THRESHOLD) -> AuthResult:
 x, fsx = load_wav(stored_wav)
 y, fsy = load_wav(test_wav)
 if fsx != fsy:
 raise ValueError(f"Sample rates differ: {fsx} vs {fsy}. Resample one to match.")
 # Filter -> normalize -> time align -> r
 xf = bandpass_filter(x, fsx)
 yf = bandpass_filter(y, fsy)
 x_al, y_al, lag = time_align_by_xcorr(xf, yf)
 r = pearson_r(x_al, y_al)
 # Plot signals for visualization
 plot_signals(stored_wav, test_wav, r, r >= threshold)
 return AuthResult(r=r, decision=(r >= threshold), threshold=threshold, lag_samples=lag)
# ------------------------
# Interactive demo (enroll + verify)
# ------------------------
def interactive_demo(threshold: float = DEFAULT_THRESHOLD,
 duration: float = DEFAULT_DURATION,
 phrase_hint: Optional[str] = None):
 print("\n=== Audio Password Enrollment ===")
 if phrase_hint:
 print(f"Say the phrase: \"{phrase_hint}\"")
 x = record_audio(duration)
 xf = bandpass_filter(x, SAMPLE_RATE)

print("Playing stored password…")
 play_audio(xf)
 save_wav("data/stored.wav", xf, SAMPLE_RATE)
 input("\nPress ENTER for Test Audio…")
 print("\n=== Test Audio ===")
 if phrase_hint:
 print(f"Say the phrase again: \"{phrase_hint}\"")
 y = record_audio(duration)
 yf = bandpass_filter(y, SAMPLE_RATE)
 print("Playing test password…")
 play_audio(yf)
 save_wav("data/test.wav", yf, SAMPLE_RATE)
 res = authenticate("data/stored.wav", "data/test.wav", threshold=threshold)
 print("\n=== RESULT ===")
 print(f"Correlation r = {res.r:.4f}")
 print(f"Threshold = {res.threshold:.2f}")
 print(f"Lag (samples) = {res.lag_samples}")
 print("DECISION =", "AUTHENTICATED " if res.decision else "REJECTED ")
# ------------------------
# Batch evaluation for 4 cases
# ------------------------
@dataclass
class EvalStats:
 TP: int
 TN: int
 FP: int
 FN: int
 accuracy: float
def evaluate_pairs(csv_path: str,
 threshold: float = DEFAULT_THRESHOLD) -> EvalStats:

"""
 CSV columns (no header needed or header in any order accepted):
 stored,test,label,case
 - stored: path to enrollment/stored wav
 - test: path to test wav
 - label: 1 if same identity & same passphrase (Case-1), else 0
 - case: optional string: Case-1/Case-2/Case-3/Case-4 (for your notes)
 Example rows:
 data/userA_phrase1_enroll.wav,data/userA_phrase1_test1.wav,1,Case-1
 data/userB_phrase1_enroll.wav,data/userA_phrase1_test2.wav,0,Case-2
 data/userA_phrase2_enroll.wav,data/userA_phrase1_test3.wav,0,Case-3
 data/userB_phrase2_enroll.wav,data/userA_phrase1_test4.wav,0,Case-4
 """
 TP = TN = FP = FN = 0
 with open(csv_path, newline='') as f:
 rdr = csv.DictReader(f)
 # Fallback if no header
 if set(rdr.fieldnames or []) & {"stored", "test", "label"} != {"stored", "test", "label"}:
 f.seek(0)
 rdr = csv.reader(f)
 for row in rdr:
 stored, test, label = row[:3]
 label = int(label)
 res = authenticate(stored, test, threshold)
 pred = 1 if res.decision else 0
 if pred == 1 and label == 1: TP += 1
 elif pred == 0 and label == 0: TN += 1
 elif pred == 1 and label == 0: FP += 1
 elif pred == 0 and label == 1: FN += 1
 total = max(TP+TN+FP+FN, 1)
 return EvalStats(TP, TN, FP, FN, accuracy=(TP+TN)/total)
 for row in rdr:

stored = row["stored"]
 test = row["test"]
 label = int(row["label"])
 res = authenticate(stored, test, threshold)
 pred = 1 if res.decision else 0
 if pred == 1 and label == 1: TP += 1
 elif pred == 0 and label == 0: TN += 1
 elif pred == 1 and label == 0: FP += 1
 elif pred == 0 and label == 1: FN += 1
 total = max(TP+TN+FP+FN, 1)
 return EvalStats(TP, TN, FP, FN, accuracy=(TP+TN)/total)
# ------------------------
# CLI
# ------------------------
def main():
 import argparse
 p = argparse.ArgumentParser(
 description="Audio password verification via correlation (threshold-based).")
 p.add_argument("--mode", choices=["demo", "auth", "eval"], default="demo",
 help="demo: record+verify interactively; "
 "auth: authenticate two wav files; "
 "eval: evaluate a CSV of pairs.")
 p.add_argument("--stored", type=str, help="Stored/enrollment wav path (for mode=auth).")
 p.add_argument("--test", type=str, help="Test wav path (for mode=auth).")
 p.add_argument("--csv", type=str, help="CSV path (for mode=eval).")
 p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
help="Decision threshold.")
 p.add_argument("--duration", type=float, default=DEFAULT_DURATION, help="Recording
duration (s).")
 p.add_argument("--phrase", type=str, default=None, help="Optional passphrase hint for
demo.")
 args = p.parse_args()

if args.mode == "demo":
 interactive_demo(threshold=args.threshold, duration=args.duration,
phrase_hint=args.phrase)
 elif args.mode == "auth":
 if not args.stored or not args.test:
 raise SystemExit("--stored and --test are required for mode=auth")
 res = authenticate(args.stored, args.test, threshold=args.threshold)
 print(f"r = {res.r:.4f}, threshold = {res.threshold:.2f}, lag = {res.lag_samples} samples")
 print("AUTHENTICATE " if res.decision else "REJECT ")
 elif args.mode == "eval":
 if not args.csv:
 raise SystemExit("--csv is required for mode=eval")
 stats = evaluate_pairs(args.csv, threshold=args.threshold)
 print("\n=== EVALUATION ===")
 print(f"Threshold : {args.threshold:.2f}")
 print(f"TP : {stats.TP}")
 print(f"TN : {stats.TN}")
 print(f"FP : {stats.FP}")
 print(f"FN : {stats.FN}")
 print(f"Accuracy : {stats.accuracy*100:.2f}%")
if _name_ == "_main_":
 mai