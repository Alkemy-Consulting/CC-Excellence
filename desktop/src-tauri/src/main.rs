#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    io::{self, BufRead, BufReader},
    os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::CommandExt,
    },
    path::Path,
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use reqwest::{multipart, Client, Method, Response};
use serde::Deserialize;
use serde_json::Value;
use tauri::{ipc, AppHandle, Manager, State};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

#[derive(Deserialize)]
struct Handshake {
    port: u16,
    token: String,
}

struct SidecarProcess {
    child: Child,
    _job: OwnedHandle,
}

fn contain_process_tree(child: &Child) -> io::Result<OwnedHandle> {
    // The unnamed job handle is owned only by the app. Windows kills descendants
    // when it is closed, including a Stan process still running during app exit.
    unsafe {
        let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(handle);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of_val(&limits) as u32,
        ) == 0
            || AssignProcessToJobObject(handle, child.as_raw_handle()) == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }
}

struct Api {
    process: Mutex<Option<SidecarProcess>>,
    client: Client,
    session: Handshake,
}

impl Api {
    fn start(data: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(3700))
            .build()?;
        let executable = std::env::current_exe()?.with_file_name("ccx-sidecar.exe");
        let mut child = Command::new(executable)
            .arg("--data-dir")
            .arg(data)
            .arg("--parent-pipe")
            .creation_flags(0x08000000) // CREATE_NO_WINDOW
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let job = match contain_process_tree(&child) {
            Ok(job) => job,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error.into());
            }
        };
        let mut output = BufReader::new(child.stdout.take().ok_or("Missing sidecar stdout")?);
        let mut line = String::new();
        output.read_line(&mut line)?;
        let session = serde_json::from_str(&line)
            .map_err(|_| "The local calculation engine could not start.")?;
        Ok(Self {
            process: Mutex::new(Some(SidecarProcess { child, _job: job })),
            client,
            session,
        })
    }

    fn url(&self, path: &str) -> Result<String, String> {
        if !path.starts_with('/')
            || path.starts_with("//")
            || path.contains('\\')
            || path.contains('#')
        {
            return Err("Invalid API path.".into());
        }
        Ok(format!("http://127.0.0.1:{}{path}", self.session.port))
    }

    fn stop(&self) {
        let Ok(mut process) = self.process.lock() else {
            return;
        };
        let Some(mut process) = process.take() else {
            return;
        };
        let child = &mut process.child;
        drop(child.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(8);
        while Instant::now() < deadline {
            if child.try_wait().ok().flatten().is_some() {
                return;
            }
            thread::sleep(Duration::from_millis(40));
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

async fn checked(response: Result<Response, reqwest::Error>) -> Result<Response, String> {
    let response =
        response.map_err(|_| "Connection to the local calculation engine failed.".to_string())?;
    if response.status().is_success() {
        return Ok(response);
    }
    let status = response.status();
    let body: Value = response.json().await.unwrap_or(Value::Null);
    let detail = &body["detail"];
    if let Some(message) = detail.as_str() {
        return Err(message.to_string());
    }
    if let Some(errors) = detail.as_array() {
        let messages: Vec<_> = errors
            .iter()
            .filter_map(|entry| {
                let field = entry["loc"].as_array()?.last()?.as_str()?;
                Some(format!("{field} — {}", entry["msg"].as_str()?))
            })
            .collect();
        if !messages.is_empty() {
            return Err(messages.join("; "));
        }
    }
    Err(format!("The local API returned {status}."))
}

#[tauri::command]
async fn api_request(
    api: State<'_, Api>,
    method: String,
    path: String,
    body: Option<Value>,
) -> Result<Value, String> {
    let method = match method.as_str() {
        "GET" => Method::GET,
        "POST" => Method::POST,
        "PUT" => Method::PUT,
        _ => return Err("Unsupported API method.".into()),
    };
    let url = api.url(&path)?;
    let mut request = api
        .client
        .request(method.clone(), &url)
        .bearer_auth(&api.session.token);
    if let Some(body) = body {
        request = request.json(&body);
    }
    if path == "/health" {
        for _ in 0..40 {
            if let Ok(res) = api
                .client
                .get(&url)
                .bearer_auth(&api.session.token)
                .send()
                .await
            {
                return checked(Ok(res))
                    .await?
                    .json()
                    .await
                    .map_err(|e| e.to_string());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    checked(request.send().await)
        .await?
        .json()
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn upload(api: State<'_, Api>, request: ipc::Request<'_>) -> Result<Value, String> {
    let path = request
        .headers()
        .get("x-ccx-path")
        .and_then(|v| v.to_str().ok())
        .ok_or("Missing import path.")?;
    let encoded = request
        .headers()
        .get("x-ccx-filename")
        .and_then(|v| v.to_str().ok())
        .ok_or("Missing filename.")?;
    let name: String = serde_json::from_str(encoded).map_err(|_| "Invalid filename.")?;
    let ipc::InvokeBody::Raw(data) = request.body() else {
        return Err("Missing file contents.".into());
    };
    let max = if path == "/workspace-import" { 100 } else { 25 } * 1024 * 1024;
    if data.len() > max {
        return Err("The selected file is too large.".into());
    }
    let part = multipart::Part::bytes(data.clone()).file_name(name);
    let response = api
        .client
        .post(api.url(path)?)
        .bearer_auth(&api.session.token)
        .multipart(multipart::Form::new().part("file", part))
        .send()
        .await;
    checked(response)
        .await?
        .json()
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn download(api: State<'_, Api>, path: String) -> Result<ipc::Response, String> {
    let response = checked(
        api.client
            .get(api.url(&path)?)
            .bearer_auth(&api.session.token)
            .send()
            .await,
    )
    .await?;
    Ok(ipc::Response::new(
        response.bytes().await.map_err(|e| e.to_string())?.to_vec(),
    ))
}

fn stop_sidecar(app: &AppHandle) {
    if let Some(api) = app.try_state::<Api>() {
        api.stop();
    }
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let api = Api::start(&app.path().app_local_data_dir()?)?;
            app.manage(api);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![api_request, upload, download])
        .build(tauri::generate_context!())
        .expect("Could not start CC Excellence")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                stop_sidecar(app);
            }
        });
}
