# BB84 Channel Simulator, Sifting và Parameter Estimation

Simulator sinh click BB84 theo batch cho Alice và Bob. Sifting giữ các click trùng basis sau khi kiểm tra hai batch đã đồng bộ theo gate counter. Xác suất phát hiện hiệu dụng quyết định số xung cần để thu một batch. Đồng hồ mô phỏng tính từ số xung, nên có thể chạy hết phiên mà không chờ theo thời gian thực.

## Cài đặt và chạy

Yêu cầu Python 3.10 trở lên. Các lệnh dưới đây dùng Python 3.12, phiên bản đã chạy kiểm thử. Dependency được khai báo trong `pyproject.toml` và pip chọn phiên bản tương thích với Python trong môi trường ảo. Chạy từ thư mục gốc của repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Cài từ bản sao tạm để setuptools sinh metadata ngoài cây mã nguồn.
build_dir=$(mktemp -d)
cp -R pyproject.toml README.md qkd_sim "$build_dir/"
python -m pip install "${build_dir}[test,dev,notebook]"
rm -r -- "$build_dir"
PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider
ruff check --no-cache .
ruff format --no-cache --check .
python examples/simulate.py configs/default.json
```

Với [cấu hình mặc định](configs/default.json), tốc độ danh định là 162.281,45 click/s, mỗi batch có 1.024 click trên 631.002 xung, kéo dài 6,31002 ms và có GC step bằng 616. Phiên 5 s trả về 792 batch đầy đủ, tổng cộng 811.008 click. Batch cuối đến tại 4,99753584 s.

Ruff kiểm tra lỗi tĩnh và định dạng Python. Nhóm `dev` cung cấp Ruff cho phát triển. Khi thay đổi mã, chạy lại bước cài từ bản sao tạm để cập nhật gói trong venv. Setuptools vẫn có thể tạo `*.egg-info/` khi cài trực tiếp từ checkout, và Git đã bỏ qua thư mục đó.

## Cấu trúc và cấu hình

| Đường dẫn | Nội dung |
| --- | --- |
| `configs/default.json` | Cấu hình chạy mặc định, tham chiếu profile Fixed. |
| `configs/profiles/` | Tám profile JSON và trace CSV mẫu. |
| `qkd_sim/` | Cấu hình, bộ sinh batch, model dữ liệu, QBER, sifting và PE. |
| `examples/simulate.py` | Chạy mô phỏng và in thống kê offline. |
| `notebooks/` | Notebook 01 kiểm chứng simulator, notebook 02 kiểm chứng sifting, notebook 03 kiểm chứng PE và các notebook dành cho giai đoạn sau. |
| `tests/` | Kiểm thử simulator, cấu hình, hợp đồng dữ liệu và profile. |

Để tạo thí nghiệm mới, sao chép `default.json` trong `configs/` và chỉnh `random_seed`, `batch_size`, `pulse_rate_hz`, `detection_probability` hoặc `simulation_duration_s`. Trường `qber_profile` nhận đường dẫn profile JSON hoặc một object inline. Đường dẫn profile tương đối tính từ file cấu hình chính. Trường `file` của profile CSV tính từ thư mục của file JSON khai báo nó. CSV tiếp tục hoạt động sau khi đổi working directory hoặc thay seed bằng `dataclasses.replace`.

```bash
python examples/simulate.py configs/default.json --profile configs/profiles/gaussian.json
```

Trong Python, dùng `SimulationConfig.from_json(...)` để đọc cấu hình chung và `config.with_qber_profile(...)` để thay profile. Có thể đổi các tham số khác bằng `dataclasses.replace(config, random_seed=123, batch_size=2048)`. Các script và notebook dùng file cấu hình chung. Constructor Python vẫn hỗ trợ tạo cấu hình mặc định độc lập khi dùng thư viện.

## Notebook

Sau khi cài nhóm `notebook` bằng lệnh trên, mở JupyterLab từ thư mục gốc trong môi trường ảo đang kích hoạt.

```bash
jupyter lab notebooks/01_channel_simulator.ipynb notebooks/02_sifting.ipynb notebooks/03_parameter_estimation.ipynb
```

Chọn kernel Python của môi trường ảo và chạy lần lượt bằng **Shift+Enter**, hoặc chọn **Run → Run All Cells**. Notebook đầu tiên kiểm tra timing, phân phối click, tám profile QBER và khả năng tái lập. Notebook 02 minh họa dữ liệu trước và sau sifting, phân phối basis, tốc độ bit giữ lại và thời gian xử lý. Notebook 03 so sánh PE theo thời gian trên tám profile. Notebook 04–07 giữ chỗ cho các giai đoạn sau.

## Dữ liệu và đồng hồ mô phỏng

```python
from qkd_sim import ChannelSimulator, SimulationConfig

config = SimulationConfig.from_json("configs/default.json")
for batch in ChannelSimulator(config):
    alice_batch = batch.alice
    bob_batch = batch.bob
    validation_data = batch.ground_truth  # Dùng để kiểm chứng offline.
```

Mỗi `ClickBatch` của một bên chứa mảng `bit` và `basis` của bên đó cùng metadata thời gian. `timing.gate_counter[i]` và `timing.timestamp_s[i]` định danh click ở cùng vị trí. Hai bên dùng chung metadata thời gian công khai và có mảng bit/basis riêng. Khi tích hợp tầng tiếp theo, chuyển trực tiếp từng `ClickBatch` cho bên tương ứng. `SimulatedBatch` là đầu ra nội bộ của simulator, còn `ground_truth` chứa xác suất lỗi đã cấu hình và các lần flip đã sinh.

Có thể tạo `ClickTiming` và `ClickBatch` từ dữ liệu bên ngoài. Các cột là mảng một chiều cùng độ dài, bit và basis nhận giá trị nhị phân, GC và timestamp tăng nghiêm ngặt, timestamp thuộc cửa sổ `[start_time_s, arrival_time_s)`. Simulator tạo sẵn dữ liệu theo hợp đồng này và bỏ qua việc quét lại từng cột trên đường sinh nội bộ. Với phần cứng, Alice và Bob có thể nhận batch khác kích thước hoặc khác thời điểm. Tầng tích hợp sau này cần ghép click theo **session và GC**. `batch_index` phục vụ theo dõi thứ tự batch cục bộ. Sifting nhận trực tiếp `ClickBatch` của từng bên.

| Đại lượng | Quy tắc |
| --- | --- |
| Số xung mỗi batch | `batch_pulse_count = round(batch_size / detection_probability)`. Khi đúng nửa đơn vị, làm tròn lên theo Rust `f64::round` trên đầu vào dương. |
| Thời lượng batch | `batch_duration_s = batch_pulse_count / pulse_rate_hz`. |
| Bước GC nội batch | `gc_step = max(1, batch_pulse_count // batch_size)`. |
| GC đầu batch | `base_gc = batch_index * batch_pulse_count`, với batch đầu ở GC 0. |
| Timestamp click thứ `i` | `(base_gc + i * gc_step) / pulse_rate_hz`, với `i` tính từ 0. |
| Thời điểm bắt đầu batch | `base_gc / pulse_rate_hz`. |
| Thời điểm batch đến | `(base_gc + batch_pulse_count) / pulse_rate_hz`. Có thể dùng batch khi thời điểm này nằm trong thời lượng mô phỏng, kể cả bằng đúng giới hạn. |

Khoảng cách GC từ click cuối của một batch tới click đầu batch sau bằng `gc_step + batch_pulse_count % batch_size`. Số dư thuộc về cửa sổ thu của batch trước. Vị trí click được bố trí đều trong mỗi batch. `detection_probability` nằm trong `(0, 1]` và điều khiển tốc độ trung bình, với số click cố định cho mỗi batch.

## Quy ước bit và basis

Alice chọn bit và basis độc lập, đồng đều. Bob chọn basis đồng đều. Kết quả lý tưởng của Bob bằng bit của Alice khi trùng basis và là bit ngẫu nhiên độc lập khi khác basis. Simulator áp dụng một phép thử Bernoulli với xác suất QBER của từng click để lật bit Bob.

Simulator dùng basis đã giải mã `0 = Z`, `1 = X`. Bảng dưới đối chiếu với decoder QLine được repository cũ sử dụng, giúp giữ đúng ngữ nghĩa khi tích hợp. Kết quả Bob đã giải mã là `GCR_result ^ flip`. Giao diện Python lưu trực tiếp bit Bob đã giải mã để thuật toán sau này có thể dùng chung quy ước bit/basis cho cả hai bên. [Decoder QLine](https://github.com/Veriqloud/applications_on_qline/blob/d370ea3caf97f7f8f9a0145fb741f3a4eedf43ae/Q_digital_signatures/helpers/utils.py#L607) · [Bảng decoder trong repository cũ](https://github.com/NgocDungK68/qkd-veriqloud-simulation/blob/7fd21cefa90101b968977cfcf6a0a4401587afe5/qline_sim/post_processing/sifting.py)

| State index | Alice `(bit, basis)` | Bob `(flip, basis)` |
| --- | --- | --- |
| 0 | (0, X) | (0, Z) |
| 1 | (1, Z) | (1, X) |
| 2 | (0, Z) | (0, X) |
| 3 | (1, X) | (1, Z) |

## Sifting

```python
from qkd_sim import ChannelSimulator, SimulationConfig, sift_batch

config = SimulationConfig.from_json("configs/default.json")
for batch in ChannelSimulator(config):
    sifted = sift_batch(batch.alice, batch.bob)
    print(sifted.raw_click_count, sifted.sifted_bit_count, sifted.available_time_s)
```

`sift_batch(alice, bob)` xử lý ngay một cặp acquisition batch. Bên gọi cung cấp hai batch thuộc cùng session. Hai dãy GC phải giống nhau cả về độ dài, giá trị và thứ tự, nếu lệch hàm báo `ValueError`. Khi tích hợp phần cứng, bước ghép lại các batch bất đồng bộ diễn ra trước lời gọi này.

Trong mô phỏng, kênh classical được giả định đã xác thực. Alice công bố basis, Bob trả mask vị trí trùng basis và mỗi bên áp dụng mask cho bit cục bộ. Trao đổi được biểu diễn trong bộ nhớ bằng phép so sánh hai cột basis, giữ cả Z và X. Hàm chỉ nhận payload của hai bên, và quyết định giữ click chỉ dựa trên basis sau khi đã kiểm tra GC.

| Trường của `SiftedBatch` | Ý nghĩa |
| --- | --- |
| `alice_bits`, `bob_bits` | Hai mảng bit cục bộ sau khi áp dụng mask, giữ nguyên giá trị và thứ tự. |
| `basis`, `gate_counter` | Basis chung và GC của các click giữ lại. |
| `alice_timing`, `bob_timing` | Timestamp gốc của từng bên và GC chung, theo thứ tự click. |
| `available_time_s` | Thời điểm đến muộn hơn của hai batch theo đồng hồ mô phỏng. |
| `raw_click_count`, `sifted_bit_count` | Số click đầu vào và số bit giữ lại tính trên mỗi bên. Nếu không trùng basis, đầu ra có các cột rỗng. |

`available_time_s` giả định trao đổi basis tức thời trong mô phỏng. Notebook đo thời gian thực thi của hàm bằng `perf_counter_ns` và báo riêng. Sifted key rate trong notebook là số bit giữ lại mỗi bên chia cho thời lượng mô phỏng. Việc xác thực kênh thực tế, độ trễ mạng và các bước sau PE thuộc phạm vi tích hợp sau này.

### Đối chiếu sifting với VeriQloud

- `applications_on_qline` dùng basis Alice gửi đến và trả danh sách chỉ số trùng basis trong QDS. Hàm QDS làm việc với stream và trạng thái của ứng dụng. Python triển khai lại phép chọn này bằng mask NumPy trên hai `ClickBatch` đã giải mã. [QDS tại `308758f`](https://github.com/Veriqloud/applications_on_qline/blob/308758f15f43285c8e7d05f4fb277e6397aca5bc/Q_digital_signatures/helpers/qkd.py)
- `kiwi_hw_control` tách GC cùng kết quả đo từ GCR ở Bob và chuyển GC cho Alice ở tầng thu nhận. Sifting Python nhận các GC đã tập hợp và kiểm tra hai dãy khớp chính xác trước khi đối chiếu basis. [GC Bob tại `e7cb8e1`](https://github.com/Veriqloud/kiwi_hw_control/blob/e7cb8e15342779c1ca40b7f06b22f58b6273041e/gc/src/bin/bob.rs#L95) · [GC Alice](https://github.com/Veriqloud/kiwi_hw_control/blob/e7cb8e15342779c1ca40b7f06b22f58b6273041e/gc/src/bin/alice.rs#L60)
- Repository cũ dùng hàm `sift` nhận byte FIFO, giải mã state index và áp dụng XOR để ra bit Bob. `ClickBatch` đã mang bit/basis giải mã, nên hàm mới giữ nguyên các bit này và bảo toàn GC cùng timestamp. Không có dependency VeriQloud được import khi chạy. [Sifting cũ tại `7fd21ce`](https://github.com/NgocDungK68/qkd-veriqloud-simulation/blob/7fd21cefa90101b968977cfcf6a0a4401587afe5/qline_sim/post_processing/sifting.py#L30)

## Parameter Estimation (PE)

`SiftedBuffer` nhận các batch đã sift theo thứ tự GC và timestamp của **một session**. `pop(m)` lấy đúng `m` bit mỗi bên theo FIFO, kể cả khi ranh giới block cắt ngang batch. Khi chưa đủ dữ liệu, hàm trả `None` và giữ nguyên phần dư. `len(buffer)` trả số bit đang chờ. `SiftedBlock` giữ bit Alice/Bob, basis, GC, hai timestamp gốc và thời điểm khả dụng muộn nhất của các batch đóng góp.

```python
import numpy as np
from qkd_sim import SiftedBuffer, estimate_pe, select_pe_indices, sift_batch

# channel là ChannelSimulator đã cấu hình. Chốt tham số trước khi chạy.
m, ratio, threshold = 4096, 0.5, 0.04
rng = np.random.default_rng(1234)  # RNG riêng phục vụ tái lập thí nghiệm.
buffer = SiftedBuffer()
for pair in channel:
    buffer.append(sift_batch(pair.alice, pair.bob))
    while (block := buffer.pop(m)) is not None:
        indices = select_pe_indices(m, ratio, rng)
        result = estimate_pe(block, indices, threshold)
        if result.accepted:
            remaining = result.remaining  # Bit chưa công khai của từng bên, còn có thể khác nhau.
```

Alice lấy đều một tập `k = ceil(m * sample_ratio)` vị trí không hoàn lại trên toàn bộ block, với `1 ≤ k < m`. Cả X và Z đều đủ điều kiện vào mẫu và phần giữ lại. `estimate_pe` mô phỏng Alice công khai chỉ số và bit mẫu của mình, Bob so với bit cục bộ cùng vị trí. Bob có thể trả số lỗi hoặc QBER qua kênh cổ điển đã xác thực. `PEResult` ghi chỉ số, số lỗi, QBER mẫu, ngưỡng, kích thước block và thời điểm khả dụng. Khi QBER mẫu ≤ ngưỡng, phần bù của mẫu giữ nguyên thứ tự và metadata. Khi abort, `remaining` bằng `None`. Notebook chạy tiếp để thống kê các block độc lập. Thời gian trên đồ thị dùng đồng hồ mô phỏng với giả định trao đổi tức thời.

Luồng trên dựa vào mã QDS của VeriQloud: Alice tráo danh sách vị trí rồi công khai chỉ số cùng bit mẫu; Bob tính tỷ lệ sai khác. Simulator chọn trực tiếp bằng NumPy và suy ra tập vị trí còn lại từ phần bù. Hai hàm chọn và so sánh tách biệt để adapter sau này có thể đặt trao đổi thông điệp giữa chúng. [VeriQloud QDS tại commit 308758f](https://github.com/Veriqloud/applications_on_qline/blob/308758f15f43285c8e7d05f4fb277e6397aca5bc/Q_digital_signatures/helpers/qkd.py)

### Ý nghĩa của finite-key bound

Với `m=n_total`, `k=n_sample` và ngưỡng cố định δ, hàm `finite_key_bound(m, k, δ, ε_PE)` trả **δ + ν** sau khi đảo thành phần PE của Eq. (58) bằng log tự nhiên:

```text
ε_PE(ν) = 2 exp(−(m−k) k² ν² / [m(k+1)])
ν = sqrt(m(k+1) ln(2/ε_PE) / [(m−k) k²])
```

Nếu δ + ν ≥ 1/2, hàm báo `ValueError` vì nghiệm nằm ngoài miền ν của Theorem 3. QBER mẫu là số lỗi công khai chia cho k. Còn δ + ν là tham số phase-error dùng trong hạng entropy của chứng minh trên nhánh pass. Không được diễn giải ε_PE như xác suất lỗi có điều kiện sau khi một block cụ thể pass, hay dùng riêng công thức này để công bố độ dài khóa bí mật. [Tomamichel & Leverrier (2017), Theorem 3, Eqs. (57)–(58)](https://arxiv.org/pdf/1506.08458#page=16)

Để viện dẫn chứng minh cho thiết bị thực, cần xác định trước security epoch, số tín hiệu thu, quy tắc dừng, m, k, δ và ngân sách lỗi. Tập mẫu phải độc lập với dữ liệu, basis và thông tin đối phương, được chọn bằng randomness riêng đáng tin cậy sau khi block đã cố định. Seed tái lập của NumPy dùng cho mô phỏng. Phải kiểm tra giả định về thiết bị, tính bổ sung của hai phép đo, điều kiện phát hiện độc lập basis và kênh cổ điển xác thực. Với phương án delayed basis announcement, đóng epoch thu nhận trước khi công bố basis của epoch đó. Buffer FIFO nằm sau sifting nên không thể trì hoãn ngược thông tin basis đã công bố theo acquisition batch. Việc áp dụng proof cho iterative sifting hiện tại vẫn cần lập luận riêng. [Giao thức và phép quy giản prepare-and-measure trong bài báo](https://arxiv.org/abs/1506.08458)

Khi composition, phân bổ ngân sách theo epoch và theo bước, tính cả PE, correctness/verification, privacy amplification và xác thực; đồng thời hạch toán leakage của reconciliation. Nhiều epoch cần ngân sách tổng cho tất cả các lần chạy. Việc đổi block size, cỡ mẫu hoặc ngưỡng theo quan sát trong epoch cần một phân tích bảo mật phù hợp. Các bảng và đồ thị hiện chỉ xác nhận hành vi mô phỏng.

## QBER theo thời gian

Đặt một object `qber_profile` trong JSON. Tên trường `type` chọn profile và giá trị tên chấp nhận cả chữ hoa lẫn chữ thường. Các tham số dưới đây dùng tên từ repository cũ. `update_interval_s` là tham số mới và cần khai báo với Uniform hoặc Gaussian. Mặc định dùng Fixed 0,02 từ bộ kịch bản cũ. [Cấu hình kịch bản cũ](https://github.com/NgocDungK68/qkd-veriqloud-simulation/blob/7fd21cefa90101b968977cfcf6a0a4401587afe5/qline_sim/profiles.json)

| Profile | Các trường ngoài `type` | Quy luật |
| --- | --- | --- |
| Fixed | `value` | Xác suất cố định. |
| Uniform | `min`, `max`, `update_interval_s` | Một mẫu Uniform cho mỗi khoảng cập nhật. |
| Gaussian | `mean`, `std_dev`, `update_interval_s` | Một mẫu chuẩn cho mỗi khoảng cập nhật, giới hạn kết quả vào [0, 1]. |
| Drift | `initial`, `slope_per_s` | Tuyến tính theo thời gian, giới hạn vào [0, 1]. |
| Sinusoidal | `mean`, `amplitude`, `period_s` | Dao động sin, khởi đầu tại giá trị trung bình, giới hạn vào [0, 1]. |
| Burst | `baseline`, `peak`, `start_s`, `duration_s` | Dùng `peak` từ `start_s` đến trước `start_s + duration_s`. |
| Step | `before`, `after`, `at_s` | Dùng `after` từ `at_s` trở đi. |
| CSV | `file` | Đọc header `time_s,qber` với mốc tăng nghiêm ngặt. Giữ giá trị gần nhất về phía trước trong mỗi khoảng. Trước mốc đầu dùng giá trị đầu và sau mốc cuối giữ giá trị cuối. |

Ví dụ cấu hình Uniform dùng `{"type": "Uniform", "min": 0.01, "max": 0.08, "update_interval_s": 0.25}`. Lịch cập nhật bắt đầu tại 0 s. Mỗi khoảng có một mẫu xác định bởi seed và chỉ số khoảng, độc lập với thứ tự truy vấn, batch size và luồng RNG của kênh. Hai profile Uniform và Gaussian dùng chu kỳ 0,25 s trong bộ cấu hình chung. Đây là giả định mô phỏng và có thể đổi qua `update_interval_s`.

`config.profile(t)` nhận một timestamp hoặc mảng timestamp. Simulator gọi profile trên timestamp của từng click. Configured QBER là xác suất lật bit của simulator. Observed QBER offline là tỷ lệ bit khác nhau trên toàn bộ click trùng basis trong tập được phân tích. PE-estimated QBER là ước lượng từ mẫu ngẫu nhiên được công khai ở tầng PE.

## Tái lập và giới hạn

- Với cùng cấu hình, seed và phiên bản NumPy, các lần chạy dùng lại luồng ngẫu nhiên của kênh và luồng riêng của QBER. Cùng timestamp cho cùng xác suất QBER dù đổi thứ tự truy vấn hoặc cách đóng gói batch. Đổi acquisition batch size có thể đổi tập timestamp do quy tắc làm tròn số xung và GC step.
- Khi benchmark sau này, baseline và phương pháp adaptive cần đọc cùng một input trace, bao gồm dữ liệu click của cả hai bên và metadata session. Nếu cần ground truth để chấm điểm offline, giữ nó ở phía đánh giá.
- Simulation time đi theo số xung. Thời gian chạy thuật toán phải đo riêng bằng đồng hồ thực thi. Mô phỏng hiện dùng số click cố định mỗi batch, lịch click đều theo GC, xác suất phát hiện hiệu dụng và một đồng hồ phiên chung.
- Phạm vi tương thích hiện tại gồm ngữ nghĩa bit/basis và clock theo xung. Giao diện phần cứng, FIFO, đồng bộ session từ thiết bị, mô hình vật lý chi tiết, EC, EV, PA và adaptive block thuộc các giai đoạn sau.

## Đối chiếu VeriQloud

Toàn bộ mã chạy của phiên bản này là Python và NumPy. Các crate Rust và giao diện FIFO được tham khảo để giữ ngữ nghĩa. Trong các repository đã xem, chưa xác minh được API Python import trực tiếp cho `QkdBatch` và bộ sinh correlation.

- **`hw_sim`**. Đã đọc `master` trên GitHub ở `96456cfabc7d060a7db233b6fe0686cf3a37aeed` và đối chiếu với bản local `0a6ff0dd8d8f60e5e7fcf271518aa627bb404885`. `QkdBatch` giữ `base_gc`, `gc_step`, hai mảng state index, kết quả đo bit-packed và cờ decoy. `generate_correlation_batch` sinh setting, tính xác suất đo theo bảng góc rồi áp dụng ngưỡng QBER kiểu `u16`. `generate_batch` gắn GC theo xung và có thể đợi tới thời điểm phát batch. Các công thức Python giữ cơ chế GC theo xung, với offset phiên bằng 0 và thời gian đến tính theo đồng hồ mô phỏng. [Commit master](https://github.com/Veriqloud/hw_sim/commit/96456cfabc7d060a7db233b6fe0686cf3a37aeed) · [QkdBatch](https://github.com/Veriqloud/hw_sim/blob/96456cfabc7d060a7db233b6fe0686cf3a37aeed/sim_lib/src/simulation/batches.rs) · [Correlation và timing](https://github.com/Veriqloud/hw_sim/blob/96456cfabc7d060a7db233b6fe0686cf3a37aeed/sim_lib/src/simulation/mod.rs)
- **`kiwi_hw_control`**. Đã đọc `master` ở `e7cb8e15342779c1ca40b7f06b22f58b6273041e`. `gc/src/hw.rs` tách GC và result từ bản ghi GCR, với buffer đọc tối đa 256 click ở commit này. Demo cũ sửa giới hạn đọc lên 1.024 để khớp batch simulator. Python dùng `batch_size` cấu hình được và trả các cột NumPy trong bộ nhớ. [Commit master](https://github.com/Veriqloud/kiwi_hw_control/commit/e7cb8e15342779c1ca40b7f06b22f58b6273041e) · [GC/GCR reader](https://github.com/Veriqloud/kiwi_hw_control/blob/e7cb8e15342779c1ca40b7f06b22f58b6273041e/gc/src/hw.rs)
- **Repository cũ**. Đã đọc `7fd21cefa90101b968977cfcf6a0a4401587afe5`. `qline_sim/setup.sh` chọn đúng hai commit master nêu trên và áp dụng `hw_sim.patch`. Các gitlink ở root trỏ tới `hw_sim` `d284b4677bc254301d6cb8efcb10cf389e7e1fff` và `kiwi_hw_control` `45088cc331a6926c190a188622b0cb2dd180fc48`. Bản `hw_sim` theo gitlink cũ tăng GC theo số sự kiện và tính thời gian đợi theo `event_count * pulse_distance / eta`. Demo `qline_sim` dùng bản theo setup script, lấy một giá trị QBER cấu hình ở đầu mỗi batch. Python triển khai lại tám quy luật theo thời gian, cùng phép đo BB84 lý tưởng và phép thử Bernoulli số thực. RNG NumPy được seed riêng cho kênh và QBER, nên mục tiêu tương thích là ngữ nghĩa dữ liệu và công thức thời gian. [Commit cũ](https://github.com/NgocDungK68/qkd-veriqloud-simulation/commit/7fd21cefa90101b968977cfcf6a0a4401587afe5) · [Setup script](https://github.com/NgocDungK68/qkd-veriqloud-simulation/blob/7fd21cefa90101b968977cfcf6a0a4401587afe5/qline_sim/setup.sh) · [Patch cũ](https://github.com/NgocDungK68/qkd-veriqloud-simulation/blob/7fd21cefa90101b968977cfcf6a0a4401587afe5/qline_sim/hw_sim.patch) · [Simulator theo gitlink](https://github.com/Veriqloud/hw_sim/blob/d284b4677bc254301d6cb8efcb10cf389e7e1fff/simulator/src/backend/simulation/mod.rs)
