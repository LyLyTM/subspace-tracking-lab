# subspace-tracking-lab

Mô phỏng đồ chơi của **Online Subspace Tracking for Kronecker
Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo**
([arXiv:2612.27616](https://arxiv.org/abs/2612.27616), nộp 16/12/2026):
các optimizer Kronecker (SOAP, KL-Shampoo) thắng AdamW về loss/token nhưng
giữ eigenbasis của factor luôn tươi thì đắt khi layer rộng. SOAP giữ moment
Adam **trong basis đã xoay** nên mỗi lần đổi basis phải transport moment;
coupled KL-Shampoo giữ moment ở **tọa độ tham số**, basis chỉ để dựng
whitener, nên whitener identity-plus-low-rank vẫn tác động mọi hướng và
không moment nào phải di chuyển. Bài báo báo (FineWeb-Edu 124M/417M):
one-sided SOAP khớp two-sided trong 0,003 nats ở 417M với −68% byte state,
6,5× nhanh hơn; coupled KL-Shampoo thấp hơn AdamW 0,056–0,057 nats;
SpikeFlat-KL rank 256 thấp hơn AdamW 0,039 nats với state ít hơn cả BF16
AdamW (số tác giả công bố, chưa tái lập nguyên trạng — repo này kiểm chứng
cơ chế bằng bài toán bậc hai Kronecker tổng hợp riêng).

*English summary: Kronecker quadratic with rotating gradient-noise
covariance; Adam vs SOAP (full/panel/low-rank basis, with/without moment
transport, one/two-sided) vs coupled KL-Shampoo (dense / identity-plus-
low-rank / truncated whitener); drift, refresh period, panel size, rank,
factor-EMA lag, degenerate-subspace invariance, Davis–Kahan estimation
angles, and explicit state-byte / refresh-flop accounting.*

## Mô hình

- `f(W) = ½ tr((W−W*)ᵀ A (W−W*) B)`, `W` 24×24, Hessian Kronecker
  `A⊗B` (cond A = 31, cond B = 10 mặc định), nhiễu gradient có hiệp
  phương sai hàng với eigenbasis **xoay dần** tốc độ ω (drift mà tracker
  phải đuổi theo). Factor `L = EMA[GGᵀ]`, `R = EMA[GᵀG]` ước lượng online
  như Shampoo/SOAP; mọi optimizer dùng chung luồng gradient theo seed,
  lr chỉnh riêng từng phương pháp, loss trung bình 50 bước cuối, 3 seed.
- SOAP: Adam trong basis eigen của L (và R nếu two-sided), transport
  moment khi refresh (`m` xoay chính xác; `v` chéo biến đổi
  `(R²)ᵀv(S²)`, chính xác chỉ khi thành phần gradient trong basis cũ độc
  lập). Panel refresh: chỉ làm tươi panel eigenvector dẫn đầu, phần bù
  trực giao hoá lại từ basis cũ (cũ theo cấu trúc). `soap_lr`: panel =
  rank, phần bù đóng băng.
- Coupled: whiten gradient `W_L G W_R` với `W = L^(−1/4)` chuẩn hoá
  trung bình nhân eigenvalue = 1, moment Adam ở tọa độ tham số, whitener
  dựng lại theo chu kỳ refresh. `coupled_lr`: identity-plus-low-rank
  `I + U diag(s_r−1) Uᵀ`; `coupled_trunc`: `U diag(s_r) Uᵀ` (triệt tiêu
  phần bù) để đối chứng.

## Phát hiện chính (benchmark 13 bảng, ~83 giây)

- **One-sided đủ, two-sided SOAP chỉ đáng khi trục thứ hai thật sự dị
  hướng**: nhiễu 0,2: Adam 0,250, SOAP-1side 0,213, coupled 0,233,
  SOAP-2side 0,415 (tệ hơn cả Adam). Quét cond_b: SOAP-2side thua 1side
  ~1,9× ở cond_b ≤ 10, chỉ thắng khi cond_b ≥ 100 (0,089 vs 0,133) và
  thắng đậm ở 1000 (0,265 vs 2,15). Coupled hai phía bền hơn nhiều:
  0,059/0,051/0,052/0,259 theo cond_b — whitener sai trên trục yếu ít hại
  hơn basis xoay sai, vì moment không sống trong basis đó.
- **Transport là bắt buộc khi refresh thường xuyên, gần như miễn phí khi
  refresh thưa**: bỏ transport ở refresh 5/20 bước làm loss tệ 1,95×
  (0,0935 vs 0,0478), ở refresh 50 chỉ còn 1,07×. Coupled không có khái
  niệm transport: đổi whitener không chạm moment, nhưng whitener cũ hẳn
  (không refresh) vẫn tốn 0,0692 vs 0,0512 — cái giá của stale nằm ở
  preconditioner, không nằm ở moment.
- **Identity-plus là toàn bộ câu chuyện low-rank**: coupled-lr rank 2 đã
  0,0507 ≈ dense 0,0515, rank 6–12 cũng quanh 0,054; whitener truncated
  cùng rank sụp 950/524/336/56 (phần bù gradient bị xoá nên không học
  được hướng đó). Ngược lại `soap_lr` (phần bù basis đóng băng) trong đồ
  chơi này **không** suy giảm như bài báo (rank 2: 0,0482) — vì phần bù
  đóng băng vẫn là một basis trực chuẩn hợp lệ và moment tự thích nghi
  trong đó; suy giảm low-rank của SOAP thật hẳn đến từ cơ chế khác
  (moment bị nén/bỏ ở phần bù) mà mô hình này không có.
- **Drift của hiệp phương sai nhiễu gần như không cắn end-to-end**:
  ω 0→0,03 loss đứng yên ở mọi phương pháp, panel 2/6/12/24 và drift ở
  nửa phổ trên/dưới đều quanh 0,047–0,049. Góc subspace EMA–thật cũng
  do nhiễu ước lượng chi phối chứ không do lag: ω tăng 15× góc gần như
  không đổi (0,297→0,299 rad ở β=0,9), trong khi β 0,9→0,99 giảm góc
  0,31→0,09. Ở thang đồ chơi, "tracking" thực chất là bài toán giảm
  phương sai ước lượng, chưa phải bài toán đuổi drift.
- **β factor tối ưu ngược nhau giữa hai họ**: SOAP thích β=0,99
  (0,0405, tốt nhất bảng) vì basis chỉ cần hướng, scale-free; coupled
  sụp ở β=0,99 (0,118 vs 0,0515 ở 0,95) vì whitener dùng cả **tỉ lệ
  eigenvalue**, EMA chậm làm tỉ lệ đó trễ sau giai đoạn đầu. Cùng một
  factor, hai cách dùng, hai độ nhạy khác nhau với lag.
- **Suy biến là nơi coupled thắng về cấu trúc**: xoay thuần trong
  subspace suy biến làm whitener bất biến chính xác (‖Δ‖~1e-15) nhưng
  `v` chéo của SOAP đổi 14,6% tương đối — basis không xác định duy nhất
  ở chỗ eigenvalue bằng nhau, và moment chéo là thứ phải trả giá cho sự
  không duy nhất đó. Góc ước lượng subspace theo Davis–Kahan: gap
  0,02/0,1/0,5/2,0 → góc trung bình 1,34/1,15/0,28/0,07 rad với nhiễu
  0,05 — dưới gap ~2× nhiễu, "leading subspace" gần như không nhận dạng
  được, panel refresh khi đó làm tươi một hướng gần ngẫu nhiên.
- **Kế toán byte/flop (giả định ghi rõ trong code, không phải số của bài
  báo)**: coupled-lr với m+v BF16 **không bao giờ** xuống dưới BF16
  AdamW (4 + 8r/d > 4); muốn dưới phải nén cả moment — SpikeFlat-style
  (m BF16 + v factored + basis rank-r) ở d=4096, r=256 cho 2,75
  byte/param < 4, r=512 vẫn 3,50, r=1024 thì 5,00 vượt. Refresh panel
  256 rẻ hơn eigh đầy đủ 9,6×/45×/93× ở d=1024/4096/8192; refresh đầy
  đủ mỗi 50 bước ở d=8192, 4096 token/bước ăn 18% flop bước, panel 256
  chỉ 0,19% — lợi thế panel đúng là chuyện của layer rộng như bài báo
  nói, ở d=1024 nó chỉ là 2,2% vs 0,23%.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 benchmarks/bench_subspace.py    # 13 bảng, ~83 giây
```

## Giới hạn

Bài toán bậc hai 24×24, Hessian cố định, chỉ hiệp phương sai nhiễu xoay;
không có feature learning, không nén moment ở phần bù SOAP, whitener
coupled dựng từ factor EMA chứ không phải KL-Shampoo nguyên bản. Kết
luận là về cơ chế (transport, identity-plus, suy biến, lag β, kế toán
byte/flop), không phải tái lập số nats của bài báo. Hướng v0.2: Hessian
xoay cùng drift, moment phần bù bị nén thật cho soap_lr, MLP nhỏ hai lớp,
panel refresh bằng subspace iteration ấm thay vì eigh chính xác panel.
