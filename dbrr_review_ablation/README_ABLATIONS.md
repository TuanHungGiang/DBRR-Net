# Ablation DBRR-Net cho phản biện

Gói này dựa trên bản `road-extraction` cục bộ có soft-clDice và head phụ semantic S16. Giải nén thành thư mục riêng trên Kaggle. Dùng checkpoint full V4 đã train để lấy cấu hình. Launcher chỉ train các biến thể được chọn.

## Xem lệnh và chạy

Trong thư mục đã giải nén, chạy lệnh sau để kiểm tra cấu hình trước khi dùng GPU.

```bash
python run_reviewer_ablation.py \
  --full-ckpt /kaggle/input/YOUR_FULL_V4/best_calibrated_road_iou.pt \
  --variant no_guidance fusion_gate_one fusion_sum fusion_concat \
  --gpus 2 --dry-run
```

Bỏ `--dry-run` để bắt đầu train. Có thể chạy từng biến thể để dễ kiểm soát thời gian Kaggle. `--variant all` chạy tám biến thể chính. Dùng `--variant all context_s16` nếu bài vẫn phân tích lựa chọn S32. Mỗi lượt lưu vào `checkpoints/reviewer_ablation/<dataset>/seed_<seed>/<variant>/`.

Nếu đường dẫn dữ liệu đã đổi, truyền `--data-root` trỏ tới cùng dataset và danh sách ảnh. Nếu full V4 được khởi tạo bằng checkpoint ngoài, dùng `--init-ckpt` để chỉ tới **chính checkpoint khởi tạo đó** ở đường dẫn mới. `--full-ckpt` dùng để lấy recipe, còn weights khởi tạo lấy từ cấu hình train đã lưu. Chạy một lần cho mỗi checkpoint full của Massachusetts và DeepGlobe. Có thể truyền `--seed 42 43 44` để chạy thêm seed. Nếu S4 hết VRAM, giảm `--batch-size` và tăng `--accumulation-steps` tương ứng, đồng thời ghi lại thay đổi batch/GPU trong báo cáo.

| Biến thể | Thay đổi |
|---|---|
| `no_guidance` | Bỏ residual Semantic → Detail. Giữ RepVGG, Strip Pooling và final fusion. |
| `fusion_gate_one` | Bỏ riêng spatial gate cuối, tương đương đặt gate bằng 1. Giữ channel scale học được, projection, residual và refinement. |
| `fusion_sum` | Cộng hai feature đã chiếu về cùng số kênh và chuẩn hóa. Giữ refinement và decoder. |
| `fusion_concat` | Nối hai feature đã chuẩn hóa rồi Conv-BN 1×1. Giữ refinement và decoder. |
| `detail_plain` | Thay mỗi block RepVGG của Detail bằng một Conv–BN–ReLU 3×3. Giữ số block ở mỗi stage. |
| `no_asymmetric` | Bỏ nhánh 1×5 và 5×1 trong mọi RepDepthwiseBlock. Form deploy vẫn dùng kernel 5×5 để giữ cấu trúc suy luận khi so sánh. |
| `cldice_off` | Đặt hệ số clDice bằng 0. Giữ weighted CE và loss head phụ. |
| `detail_s4` | Dùng feature từ ResNet layer1 ở S4 thay cho layer2 ở S8. Semantic, skip và decoder giữ cấu trúc cũ. Final fusion chạy theo độ phân giải của Detail. |
| `context_s16` | Giữ DAPPM nhưng lấy đầu vào từ layer3 ở S16 thay cho layer4 ở S32. Nhánh Detail giữ nguyên. Layer4 được bỏ khỏi đường thực thi và số tham số của biến thể này. |
| `cldice_half` | Chạy thêm hệ số 0.5 nếu checkpoint full của bạn dùng hệ số khác. |

## Chấm điểm held-out

Dùng cùng cấu hình inference cho full và ablation. Ví dụ dưới đây dùng `flip4` như notebook ablation. Trước hết chọn ngưỡng từ `val61`, sau đó dùng chính ngưỡng đó trên `test117`. Với DeepGlobe tách theo manifest, dùng `deepglobe_eval_val` rồi `deepglobe_eval_test`.

```bash
CKPT=checkpoints/reviewer_ablation/massachusetts/seed_42/cldice_off/best_calibrated_road_iou.pt
DATA=/kaggle/input/YOUR_MASSACHUSETTS_ROOT

python test_native.py --ckpt "$CKPT" --data-root "$DATA" \
  --dataset massachusetts --subset val61 --tta-mode flip4 --search-threshold

# Thay 0.72 bằng ngưỡng VAL-CALIBRATED của run vừa chấm.
python test_native.py --ckpt "$CKPT" --data-root "$DATA" \
  --dataset massachusetts --subset test117 --tta-mode flip4 --thr 0.72 --topology
```

Tùy chọn `--topology` dùng SciPy và scikit-image. Nếu Kaggle thiếu hai gói này, cài bằng `python -m pip install scipy scikit-image`. Áp dụng cho cả full và `cldice_off`, với cùng `--topology-tolerance-px` (mặc định 2 px). Centerline F1 dùng skeleton ở độ phân giải gốc. Split/merge pair rate đo tỷ lệ cặp điểm centerline đã khớp cùng thành phần liên thông ở một phía nhưng nằm ở hai thành phần khác nhau ở phía kia, với 8-connectivity. Chỉ số này phát hiện đứt hoặc nối nhầm làm đổi thành phần liên thông. Các ca bỏ sót hoàn toàn được phản ánh ở centerline recall. Khi mẫu không có cặp hợp lệ, tỷ lệ tương ứng là `null`. Đây là chỉ số trên mask raster, sử dụng tên `split_pair_rate` và `merge_pair_rate` khi báo cáo.

Để đo chi phí của S4 và S16, dùng cùng lệnh cho từng checkpoint và checkpoint full.

```bash
python measure_latency.py --ckpt "$CKPT" --protocol single \
  --height 1024 --width 1024 --warmup 20 --iters 100
```
