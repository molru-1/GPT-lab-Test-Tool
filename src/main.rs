#![cfg_attr(all(not(debug_assertions), windows), windows_subsystem = "windows")]
//! GPT Lab GUI: 레포를 고르면 파이썬 환경을 찾아 학습·테스트·출력 테스트를 실행한다.
//! 연산은 레포의 PyTorch 코드가 하므로 PyTorch가 지원하는 GPU(CUDA/ROCm/MPS/XPU/DirectML)를 쓴다.

use eframe::egui;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;

const BACKEND: &str = include_str!("../backend/gui_backend.py");
const MAX_LOG: usize = 5000;
const PRESETS: [&str; 3] = ["Smoke", "Light", "Basic"];
// (키, 라벨, 실수 여부). 비워 두면 프리셋 기본값을 쓴다.
const FIELDS: [(&str, &str, bool); 16] = [
    ("epochs", "epoch", false),
    ("batch_size", "batch", false),
    ("learning_rate", "learning rate", true),
    ("weight_decay", "weight decay", true),
    ("grad_clip", "grad clip", true),
    ("eval_freq", "eval 주기(step)", false),
    ("eval_iter", "eval batch 수", false),
    ("emb_dim", "emb_dim", false),
    ("n_layers", "n_layers", false),
    ("n_heads", "n_heads", false),
    ("context_length", "context", false),
    ("drop_rate", "dropout", true),
    ("chars", "사용 글자(0=전부)", false),
    ("vocab_size", "vocab 크기", false),
    ("seed", "seed", false),
    ("", "", false),
];
const TORCH_HINTS: [(&str, &str); 4] = [
    ("기본(requirements.txt)", ""),
    ("NVIDIA CUDA (Windows/Linux)", "--index-url https://download.pytorch.org/whl/cu128"),
    ("AMD ROCm (Linux)", "--index-url https://download.pytorch.org/whl/rocm6.4"),
    ("DirectML (Windows AMD/Intel)", "torch-directml"),
];

enum Msg {
    Log(String),
    Devices(String),
    Done { ok: bool, then_devices: bool },
}

struct App {
    repo: String,
    data_dir: String,
    out_dir: String,
    run_name: String,
    python: String,
    vocab_file: String,
    resume: bool,        // 이어서 학습(파인튜닝)
    resume_from: String, // 이어받을 실행 이름
    cls_files: Vec<String>, // 분류 학습/검증 jsonl (비우면 데이터 폴더의 nsmc_sentiment_*)
    pip_extra: String,
    preset: usize,
    fields: Vec<String>,
    devices: Vec<(String, String)>, // (id, 표시 이름)
    device: usize,
    prompt: String,
    n_tokens: String,
    temperature: String,
    top_k: String,
    cls: Vec<String>, // 분류 학습: 학습 수, 검증 수, epoch, lr
    review: String,
    log: Vec<String>,
    rx: mpsc::Receiver<Msg>,
    tx: mpsc::Sender<Msg>,
    child: Arc<Mutex<Option<Child>>>,
    running: bool,
    ctx: egui::Context,
}

fn load_korean_font(ctx: &egui::Context) {
    let candidates = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "C:\\Windows\\Fonts\\malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ];
    for p in candidates {
        if let Ok(bytes) = std::fs::read(p) {
            let mut fonts = egui::FontDefinitions::default();
            fonts
                .font_data
                .insert("kr".into(), Arc::new(egui::FontData::from_owned(bytes)));
            for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts.families.entry(fam).or_default().push("kr".into());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from)
}

fn venv_python(repo: &Path) -> Option<PathBuf> {
    let p = if cfg!(windows) { repo.join(".venv/Scripts/python.exe") } else { repo.join(".venv/bin/python") };
    p.exists().then_some(p)
}

fn system_python() -> Option<String> {
    let names: &[&str] = if cfg!(windows) { &["py", "python", "python3"] } else { &["python3", "python"] };
    names
        .iter()
        .find(|n| {
            let mut c = Command::new(n);
            c.arg("--version").stdout(Stdio::null()).stderr(Stdio::null());
            hide_console(&mut c);
            c.status().map(|s| s.success()).unwrap_or(false)
        })
        .map(|s| s.to_string())
}

#[allow(unused_variables)]
fn hide_console(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
}

fn txt_files(dir: &str) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().map(|x| x == "txt").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        load_korean_font(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        let mut app = Self {
            repo: String::new(),
            data_dir: String::new(),
            out_dir: String::new(),
            run_name: "default".into(),
            python: String::new(),
            vocab_file: String::new(),
            resume: false,
            resume_from: "default".into(),
            cls_files: vec![String::new(); 2],
            pip_extra: String::new(),
            preset: 0,
            fields: vec![String::new(); FIELDS.len()],
            devices: vec![("auto".into(), "자동 선택".into())],
            device: 0,
            prompt: "이 영화는".into(),
            n_tokens: "40".into(),
            temperature: "0.0".into(),
            top_k: "0".into(),
            cls: ["4000", "800", "3", "0.0005"].map(String::from).to_vec(),
            review: "정말 재미있는 영화".into(),
            log: vec!["레포 폴더를 선택하세요.".into()],
            rx,
            tx,
            child: Arc::new(Mutex::new(None)),
            running: false,
            ctx: cc.egui_ctx.clone(),
        };
        // `gpt-lab-gui <레포 경로>`로 실행하면 레포를 바로 선택한 상태로 시작한다.
        if let Some(dir) = std::env::args().nth(1) {
            app.set_repo(PathBuf::from(dir));
        }
        app
    }

    fn log(&mut self, s: impl Into<String>) {
        self.log.push(s.into());
        if self.log.len() > MAX_LOG {
            self.log.drain(0..MAX_LOG / 5);
        }
    }

    /// 레포를 고르면 경로·파이썬·장치를 자동으로 채운다.
    fn set_repo(&mut self, dir: PathBuf) {
        if !dir.join("src").is_dir() || !dir.join("tests").is_dir() {
            self.log(format!("{}에 src/ 와 tests/ 가 없습니다. 올바른 레포인지 확인하세요.", dir.display()));
            return;
        }
        self.repo = dir.to_string_lossy().into();
        self.data_dir = dir.join("data").to_string_lossy().into();
        self.out_dir = dir.join("runs").to_string_lossy().into();
        self.log(format!("레포: {}", self.repo));
        match venv_python(&dir) {
            Some(p) => {
                self.python = p.to_string_lossy().into();
                self.log(format!("파이썬: {}", self.python));
                self.refresh_devices();
            }
            None => {
                self.python = system_python().unwrap_or_default();
                self.log("레포에 .venv가 없습니다. '환경 자동 설치'를 누르세요.");
            }
        }
    }

    fn refresh_devices(&mut self) {
        let args = self.backend_args("devices", None);
        self.spawn(vec![args], true, false); // then_devices=true면 끝나자마자 다시 실행해 무한 반복됨
    }

    fn backend_args(&self, cmd: &str, opts: Option<String>) -> Vec<String> {
        let script = std::env::temp_dir().join("gpt_lab_gui_backend.py");
        let _ = std::fs::write(&script, BACKEND);
        let mut a = vec!["-u".into(), script.to_string_lossy().into(), "--repo".into(), self.repo.clone(), cmd.into()];
        if let Some(o) = opts {
            a.push("--opts".into());
            a.push(o);
        }
        a
    }

    fn base_opts(&self) -> serde_json::Map<String, serde_json::Value> {
        use serde_json::json;
        let mut m = serde_json::Map::new();
        m.insert("preset".into(), json!(PRESETS[self.preset]));
        m.insert("data_dir".into(), json!(self.data_dir));
        m.insert("out_dir".into(), json!(self.out_dir));
        m.insert("run_name".into(), json!(self.run_name.trim()));
        m.insert("device".into(), json!(self.devices[self.device].0));
        m
    }

    fn train_opts(&self) -> Result<String, String> {
        let mut m = self.base_opts();
        for (i, (key, label, float)) in FIELDS.iter().enumerate() {
            let v = self.fields[i].trim();
            if key.is_empty() || v.is_empty() {
                continue;
            }
            let val = if *float {
                v.parse::<f64>().map(serde_json::Value::from).map_err(|_| format!("'{label}'에 숫자를 넣으세요: {v}"))?
            } else {
                v.parse::<i64>().map(serde_json::Value::from).map_err(|_| format!("'{label}'에 정수를 넣으세요: {v}"))?
            };
            m.insert(key.to_string(), val);
        }
        if self.resume {
            if self.resume_from.trim().is_empty() {
                return Err("이어받을 실행 이름을 입력하세요.".into());
            }
            m.insert("resume_run".into(), self.resume_from.trim().into());
        }
        if !self.vocab_file.trim().is_empty() {
            m.insert("vocab_file".into(), self.vocab_file.trim().into());
        }
        Ok(serde_json::Value::Object(m).to_string())
    }

    fn sample_opts(&self) -> Result<String, String> {
        let mut m = self.base_opts();
        let n: i64 = self.n_tokens.trim().parse().map_err(|_| "길이는 정수여야 합니다.".to_string())?;
        let t: f64 = self.temperature.trim().parse().map_err(|_| "temperature는 숫자여야 합니다.".to_string())?;
        let k: i64 = self.top_k.trim().parse().map_err(|_| "top-k는 정수여야 합니다.".to_string())?;
        m.insert("prompt".into(), self.prompt.clone().into());
        m.insert("n_tokens".into(), n.into());
        m.insert("temperature".into(), t.into());
        m.insert("top_k".into(), k.into());
        Ok(serde_json::Value::Object(m).to_string())
    }

    fn cls_opts(&self, train: bool) -> Result<String, String> {
        let mut m = self.base_opts();
        if train {
            let int = |i: usize, name: &str| self.cls[i].trim().parse::<i64>().map_err(|_| format!("'{name}'에 정수를 넣으세요."));
            m.insert("n_train".into(), int(0, "학습 수")?.into());
            m.insert("n_val".into(), int(1, "검증 수")?.into());
            m.insert("epochs".into(), int(2, "epoch")?.into());
            let lr: f64 = self.cls[3].trim().parse().map_err(|_| "lr은 숫자여야 합니다.".to_string())?;
            m.insert("lr".into(), lr.into());
            for (i, key) in ["train_file", "val_file"].iter().enumerate() {
                if !self.cls_files[i].trim().is_empty() {
                    m.insert(key.to_string(), self.cls_files[i].trim().into());
                }
            }
        } else {
            m.insert("text".into(), self.review.clone().into());
        }
        Ok(serde_json::Value::Object(m).to_string())
    }

    /// 명령들을 차례로 실행하며 출력을 로그로 흘린다. 하나라도 실패하면 멈춘다.
    fn spawn(&mut self, cmds: Vec<Vec<String>>, quiet_ok: bool, then_devices: bool) {
        if self.running {
            return;
        }
        let program = self.python.clone();
        let repo = self.repo.clone();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        let slot = self.child.clone();
        self.running = true;
        thread::spawn(move || {
            let send = |m: Msg| {
                let _ = tx.send(m);
                ctx.request_repaint();
            };
            let mut ok = true;
            for (i, args) in cmds.iter().enumerate() {
                // 첫 요소가 "@"로 시작하면 파이썬 대신 그 프로그램을 실행한다 (환경 설치용).
                let (prog, rest) = match args.first() {
                    Some(p) if p.starts_with('@') => (p[1..].to_string(), &args[1..]),
                    _ => (program.clone(), &args[..]),
                };
                let mut c = Command::new(&prog);
                c.args(rest)
                    .current_dir(&repo)
                    .env("PYTHONUTF8", "1")
                    .env("PYTHONIOENCODING", "utf-8")
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                hide_console(&mut c);
                let mut child = match c.spawn() {
                    Ok(ch) => ch,
                    Err(e) => {
                        send(Msg::Log(format!("실행 실패 ({prog}): {e}")));
                        ok = false;
                        break;
                    }
                };
                let out = child.stdout.take().unwrap();
                let err = child.stderr.take().unwrap();
                *slot.lock().unwrap() = Some(child);
                let readers: Vec<_> = [Box::new(out) as Box<dyn std::io::Read + Send>, Box::new(err)]
                    .into_iter()
                    .map(|r| {
                        let tx = tx.clone();
                        let ctx = ctx.clone();
                        thread::spawn(move || {
                            for line in BufReader::new(r).lines().map_while(Result::ok) {
                                let m = match line.strip_prefix("DEVICES ") {
                                    Some(j) => Msg::Devices(j.to_string()),
                                    None => Msg::Log(line),
                                };
                                let _ = tx.send(m);
                                ctx.request_repaint();
                            }
                        })
                    })
                    .collect();
                let status = loop {
                    let mut g = slot.lock().unwrap();
                    match g.as_mut().map(|c| c.try_wait()) {
                        Some(Ok(Some(s))) => break Some(s),
                        Some(Ok(None)) => {}
                        _ => break None, // 중지 버튼이 child를 치웠거나 오류
                    }
                    drop(g);
                    thread::sleep(Duration::from_millis(100));
                };
                for r in readers {
                    let _ = r.join();
                }
                *slot.lock().unwrap() = None;
                if !status.map(|s| s.success()).unwrap_or(false) {
                    if status.is_none() {
                        send(Msg::Log("중지됨".into()));
                    }
                    ok = false;
                    break;
                }
                if i + 1 == cmds.len() && !quiet_ok {
                    send(Msg::Log("완료".into()));
                }
            }
            send(Msg::Done { ok, then_devices });
        });
    }

    fn stop(&mut self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }

    fn setup_env(&mut self) {
        let Some(base) = system_python() else {
            self.log("시스템에 파이썬(3.10+)이 없습니다. python.org에서 설치한 뒤 다시 시도하세요.");
            return;
        };
        let venv = Path::new(&self.repo).join(".venv");
        let vpy = if cfg!(windows) { venv.join("Scripts/python.exe") } else { venv.join("bin/python") };
        let vpy_s: String = vpy.to_string_lossy().into();
        let mut cmds = vec![vec![format!("@{base}"), "-m".into(), "venv".into(), venv.to_string_lossy().into()]];
        cmds.push(vec![format!("@{vpy_s}"), "-m".into(), "pip".into(), "install".into(), "-r".into(), "requirements.txt".into()]);
        let extra = self.pip_extra.trim();
        if !extra.is_empty() {
            let mut a = vec![format!("@{vpy_s}"), "-m".into(), "pip".into(), "install".into()];
            if extra.starts_with("--") {
                a.extend(["--force-reinstall".into(), "torch".into()]);
            }
            a.extend(extra.split_whitespace().map(String::from));
            cmds.push(a);
        }
        self.python = vpy_s;
        self.log("환경 설치 중... (torch 때문에 몇 분 걸릴 수 있어요)");
        self.spawn(cmds, false, true);
    }

    fn safe_data_dir(&self) -> Result<PathBuf, String> {
        let d = Path::new(&self.data_dir).canonicalize().map_err(|_| "폴더가 없습니다.".to_string())?;
        let repo = Path::new(&self.repo).canonicalize().map_err(|_| "레포를 먼저 선택하세요.".to_string())?;
        if d == repo || repo.starts_with(&d) || Some(&d) == home_dir().as_ref() {
            return Err("레포나 그 상위 폴더, 홈 폴더는 이동·삭제할 수 없습니다.".into());
        }
        Ok(d)
    }

    fn delete_data(&mut self) {
        let d = match self.safe_data_dir() {
            Ok(d) => d,
            Err(e) => return self.log(e),
        };
        let files = txt_files(&d.to_string_lossy());
        if files.is_empty() {
            return self.log("지울 .txt 파일이 없습니다.");
        }
        let yes = rfd::MessageDialog::new()
            .set_title("삭제")
            .set_description(format!("{}\n.txt 파일 {}개를 영구 삭제합니다. 되돌릴 수 없어요.", d.display(), files.len()))
            .set_buttons(rfd::MessageButtons::YesNo)
            .show()
            == rfd::MessageDialogResult::Yes;
        if yes {
            let n = files.iter().filter(|f| std::fs::remove_file(f).is_ok()).count();
            self.log(format!("삭제: {n}/{}개 ({})", files.len(), d.display()));
        }
    }

    fn move_data(&mut self) {
        let d = match self.safe_data_dir() {
            Ok(d) => d,
            Err(e) => return self.log(e),
        };
        let files = txt_files(&d.to_string_lossy());
        if files.is_empty() {
            return self.log("옮길 .txt 파일이 없습니다.");
        }
        let Some(dest) = rfd::FileDialog::new().set_title("옮길 폴더 선택").pick_folder() else { return };
        if dest.canonicalize().ok().as_ref() == Some(&d) {
            return;
        }
        if let Some(f) = files.iter().find(|f| dest.join(f.file_name().unwrap()).exists()) {
            return self.log(format!("같은 이름 파일이 이미 있어 중단: {}", f.file_name().unwrap().to_string_lossy()));
        }
        let mut moved = 0;
        for f in &files {
            let to = dest.join(f.file_name().unwrap());
            // 다른 디스크면 rename이 실패하므로 복사 후 삭제로 대신한다.
            if std::fs::rename(f, &to).is_ok() || (std::fs::copy(f, &to).is_ok() && std::fs::remove_file(f).is_ok()) {
                moved += 1;
            }
        }
        self.data_dir = dest.to_string_lossy().into();
        self.log(format!("이동: {moved}/{}개 -> {}", files.len(), self.data_dir));
    }

    fn drain(&mut self) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Log(s) => self.log(s),
                Msg::Devices(j) => {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&j) {
                        let list: Vec<(String, String)> = v["devices"]
                            .as_array()
                            .map(|a| a.iter().filter_map(|d| Some((d["id"].as_str()?.into(), d["name"].as_str()?.into()))).collect())
                            .unwrap_or_default();
                        if !list.is_empty() {
                            let names: Vec<_> = list.iter().map(|d| d.1.as_str()).collect();
                            self.log(format!("torch {} | 장치: {}", v["torch"].as_str().unwrap_or("?"), names.join(", ")));
                            self.devices = list;
                            self.device = 0;
                        }
                    }
                }
                Msg::Done { ok, then_devices } => {
                    self.running = false;
                    if ok && then_devices && !self.repo.is_empty() {
                        if let Some(p) = venv_python(Path::new(&self.repo)) {
                            self.python = p.to_string_lossy().into();
                        }
                        self.refresh_devices();
                    }
                }
            }
        }
    }
}

fn path_row(ui: &mut egui::Ui, label: &str, value: &mut String, pick_dir: bool) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(egui::TextEdit::singleline(value).desired_width(ui.available_width() - 70.0));
        if ui.button("선택").clicked() {
            let picked = if pick_dir {
                rfd::FileDialog::new().pick_folder()
            } else {
                rfd::FileDialog::new().add_filter("vocab", &["json"]).pick_file()
            };
            if let Some(p) = picked {
                *value = p.to_string_lossy().into();
            }
        }
    });
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain();
        let idle = !self.running;
        let has_repo = !self.repo.is_empty() && !self.python.is_empty();

        egui::Panel::bottom("log").resizable(true).min_size(120.0).default_size(240.0).show(root, |ui| {
            ui.horizontal(|ui| {
                ui.strong("로그");
                if ui.button("지우기").clicked() {
                    self.log.clear();
                }
            });
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                for l in &self.log {
                    ui.add(egui::Label::new(egui::RichText::new(l).monospace()).wrap());
                }
            });
        });

        egui::CentralPanel::default().show(root, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("레포");
                    ui.add(egui::TextEdit::singleline(&mut self.repo).desired_width(ui.available_width() - 70.0).interactive(false));
                    if ui.add_enabled(idle, egui::Button::new("선택")).clicked() {
                        if let Some(d) = rfd::FileDialog::new().set_title("레포 폴더 선택").pick_folder() {
                            self.set_repo(d);
                        }
                    }
                });
                ui.add_enabled_ui(idle, |ui| {
                    path_row(ui, "파이썬", &mut self.python, false);
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("torch").selected_text("torch 설치 옵션").show_ui(ui, |ui| {
                            for (name, arg) in TORCH_HINTS {
                                if ui.selectable_label(false, name).clicked() {
                                    self.pip_extra = arg.into();
                                }
                            }
                        });
                        ui.add(egui::TextEdit::singleline(&mut self.pip_extra).hint_text("추가 pip 인자(비우면 기본)").desired_width(300.0));
                        if ui.add_enabled(!self.repo.is_empty(), egui::Button::new("환경 자동 설치")).clicked() {
                            self.setup_env();
                        }
                        if ui.add_enabled(has_repo, egui::Button::new("장치 새로고침")).clicked() {
                            self.refresh_devices();
                        }
                    });
                });
                ui.separator();

                ui.add_enabled_ui(idle, |ui| {
                    ui.strong("학습 데이터");
                    path_row(ui, "데이터 폴더", &mut self.data_dir, true);
                    ui.horizontal(|ui| {
                        ui.label(format!(".txt {}개", txt_files(&self.data_dir).len()));
                        if ui.button("이동").clicked() {
                            self.move_data();
                        }
                        if ui.button("삭제").clicked() {
                            self.delete_data();
                        }
                    });
                    ui.separator();
                    ui.strong("학습 설정 (빈칸 = 규모 기본값)");
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_label("규모").selected_text(PRESETS[self.preset]).show_ui(ui, |ui| {
                            for (i, p) in PRESETS.iter().enumerate() {
                                ui.selectable_value(&mut self.preset, i, *p);
                            }
                        });
                        let current = self.devices[self.device].1.clone();
                        egui::ComboBox::from_label("장치").selected_text(current).show_ui(ui, |ui| {
                            for (i, d) in self.devices.iter().enumerate() {
                                ui.selectable_value(&mut self.device, i, &d.1);
                            }
                        });
                        ui.label("실행 이름");
                        ui.add(egui::TextEdit::singleline(&mut self.run_name).desired_width(100.0));
                    });
                    egui::Grid::new("opts").num_columns(6).show(ui, |ui| {
                        for (i, (key, label, _)) in FIELDS.iter().enumerate() {
                            if key.is_empty() {
                                continue;
                            }
                            ui.label(*label);
                            ui.add(egui::TextEdit::singleline(&mut self.fields[i]).desired_width(80.0));
                            if i % 3 == 2 {
                                ui.end_row();
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.resume, "이어서 학습(파인튜닝)");
                        ui.label("기반 실행 이름");
                        ui.add(egui::TextEdit::singleline(&mut self.resume_from).desired_width(120.0));
                        ui.label("→ 결과는 위 '실행 이름'에 저장 (모델 크기·vocab은 기반을 따름)");
                    });
                    path_row(ui, "vocab 재사용", &mut self.vocab_file, false);
                    path_row(ui, "결과 폴더", &mut self.out_dir, true);
                });
                ui.separator();

                ui.horizontal(|ui| {
                    if ui.add_enabled(idle && has_repo, egui::Button::new("▶ 학습")).clicked() {
                        match self.train_opts() {
                            Ok(o) => {
                                let a = self.backend_args("train", Some(o));
                                self.spawn(vec![a], false, false);
                            }
                            Err(e) => self.log(e),
                        }
                    }
                    if ui.add_enabled(idle && has_repo, egui::Button::new("테스트(pytest)")).clicked() {
                        let a = ["-m", "pytest", "tests", "-q", "--no-header", "-p", "no:cacheprovider"].map(String::from).to_vec();
                        self.spawn(vec![a], false, false);
                    }
                    if ui.add_enabled(self.running, egui::Button::new("■ 중지")).clicked() {
                        self.stop();
                    }
                    if self.running {
                        ui.spinner();
                    }
                });
                ui.add_enabled_ui(idle && has_repo, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("프롬프트");
                        ui.add(egui::TextEdit::singleline(&mut self.prompt).desired_width(260.0));
                        ui.label("길이");
                        ui.add(egui::TextEdit::singleline(&mut self.n_tokens).desired_width(40.0));
                        ui.label("temp");
                        ui.add(egui::TextEdit::singleline(&mut self.temperature).desired_width(40.0));
                        ui.label("top-k");
                        ui.add(egui::TextEdit::singleline(&mut self.top_k).desired_width(40.0));
                        if ui.button("출력 테스트").clicked() {
                            match self.sample_opts() {
                                Ok(o) => {
                                    let a = self.backend_args("sample", Some(o));
                                    self.spawn(vec![a], true, false);
                                }
                                Err(e) => self.log(e),
                            }
                        }
                    });
                });
                ui.separator();
                ui.add_enabled_ui(idle && has_repo, |ui| {
                    ui.strong("감성 분류 (위 '실행 이름'의 언어 모델을 불러와 분류용으로 파인튜닝)");
                    path_row(ui, "학습 jsonl", &mut self.cls_files[0], false);
                    path_row(ui, "검증 jsonl", &mut self.cls_files[1], false);
                    ui.horizontal(|ui| {
                        for (i, label) in ["학습 수", "검증 수", "epoch", "lr"].iter().enumerate() {
                            ui.label(*label);
                            ui.add(egui::TextEdit::singleline(&mut self.cls[i]).desired_width(60.0));
                        }
                        if ui.button("분류 학습").clicked() {
                            match self.cls_opts(true) {
                                Ok(o) => {
                                    let a = self.backend_args("finetune", Some(o));
                                    self.spawn(vec![a], false, false);
                                }
                                Err(e) => self.log(e),
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("리뷰");
                        ui.add(egui::TextEdit::singleline(&mut self.review).desired_width(420.0));
                        if ui.button("분류").clicked() {
                            match self.cls_opts(false) {
                                Ok(o) => {
                                    let a = self.backend_args("classify", Some(o));
                                    self.spawn(vec![a], true, false);
                                }
                                Err(e) => self.log(e),
                            }
                        }
                    });
                });
            });
        });
    }
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([860.0, 720.0]).with_title("GPT Lab GUI"),
        ..Default::default()
    };
    eframe::run_native("GPT Lab GUI", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
