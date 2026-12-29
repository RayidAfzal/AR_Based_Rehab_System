# AR Neuro-Motor Rehabilitation System

A real-time gesture-based rehabilitation platform designed to improve neuro-motor coordination using interactive therapy games powered by computer vision.

The system uses hand tracking and motion analysis to create engaging rehabilitation exercises through multiple interactive modules.

---

## Features

- Real-time hand tracking using MediaPipe
- Multiple rehabilitation game modules
- Gesture-controlled interaction
- Motor performance analytics
- Patient session tracking
- Graphical progress reports
- Kiosk-mode deployment support
- Automatic application startup support

---

## Therapy Modules

- ### Fruit Ninja 🍉 
Gesture-controlled slicing game for improving hand movement precision and reaction time.

- ### Finger Tap 👌🏻
Finger tapping coordination and response training module.

- ### Balloon Rehab 🎈
Interactive balloon popping exercise designed to enhance hand-eye coordination, movement control, and reaction speed.

- ### Laser Slice 🪚
Fast-paced gesture slicing module focused on improving precision, reflexes, and upper-limb motor coordination.

---

## 📂 Project Structure

| Path | Contents |
|---|---|
| `Rehab.py` | Main app: patients, game launcher, history and reports |
| `game_*.py` | One file per therapy game |
| `finger_fes/` | Relay-assist (FES) prototype: Finger Touch game, safety limits, ESP32 firmware, bench test |
| `wrist_imu.py` | Wrist sensor reader used by Laser Slice |
| `Images/`, `Sounds/` | Game assets |
| `Context_v4_Relay_FES.md`, `RELAY_PROTOTYPE_NOTES.md` | Relay hardware and prototype notes |

Patient data, session results and relay logs are created when the app runs. They stay on your computer and are never committed.

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/RayidAfzal/AR_Based_Rehab_System.git
```

Move into the project directory:

```bash
cd AR_Based_Rehab_System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Run the main application:

```bash
python Rehab.py
```

---

## 🖥 Creating the Executable

Use the following command to generate the standalone executable:

```bash
pyinstaller --onefile --windowed --version-file file_version_info.txt --add-data "PATH_TO_MEDIAPIPE_FOLDER;mediapipe" --add-data "Images;Images" --add-data "sounds;sounds" --add-data "utils.py;." Rehab.py

Replace `PATH_TO_MEDIAPIPE_FOLDER` with your local MediaPipe installation path.

Example (Windows):

C:\Users\YourName\AppData\Local\Programs\Python\Python310\Lib\site-packages\mediapipe
```

The executable will be generated inside the `dist/` folder.

---

## 📊 Analytics Features

The system tracks:
- Score
- Accuracy
- Response Time
- Motor Index
- Session Progress

Reports can also be exported as PNG graphs.

---

## 🔀 Git Rules

1. **Never commit or push to `main`.**
2. Work on your own branch: `git switch -c <prefix>/<task>` (prefixes below).
3. Start from the latest `main`: `git switch main`, then `git pull`.
4. When ready: `git push -u origin <your-branch>` and open a **Pull Request** with a title and description.
5. **The PR's base must be `main`.** If it is another branch, the PR can say "Merged" while its code never reaches `main`.
6. **A teammate reviews and approves** before merging.
7. Only **Rayid** merges, using **Create a merge commit**.
8. Commit small and often with clear messages ("Add camera fallback", not "stuff").
9. Never use `git push --force`.
10. Never commit patient data, session logs or build output. **This repo is public.**

### Branch naming

| Area | Prefix | Example |
|---|---|---|
| Games | `feature/game-*` | `feature/game-pen-tracing` |
| FES and relays | `feature/fes-*` | `feature/fes-duty-limit` |
| Sensors and hardware | `feature/hardware-*` | `feature/hardware-wrist-imu` |
| App and patient data | `feature/app-*` | `feature/app-patient-history` |
| Bug fixes | `fix/*` | `fix/camera-freeze` |
| Documentation | `docs/*` | `docs/relay-wiring` |

---

## 👨‍💻 Team

- Rayid — Fruit Ninja module + System Integration
- Karthik — Finger Tap module
- Abhishek — Balloon Interaction module
- Elias — Laser Slice module

Guide:
Dr. Pradeep C

---

## 📌 Notes

- Ensure webcam permissions are enabled.
- Best experienced in fullscreen mode.
- Designed for rehabilitation demo and research purposes.

---

## 📜 License

MIT License
