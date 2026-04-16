# Brain Tumor Classification System

An advanced, end-to-end Medical Image Classification System designed to detect and classify Brain Tumors from MRI scans. The application leverages a deep learning model (TensorFlow/Keras) embedded in a Flask backend to deliver rapid inferences, complemented by Google's Gemini Vision API for robust input validation. 

It features comprehensive Role-Based Access Control (RBAC) to cater to System Administrators, Doctors, and Radiologists, complete with patient management and a medical referral workflow.

---

## 🌟 Key Features

### 1. Robust AI Classification
- Uses a trained Convolutional Neural Network (CNN) to predict MRI scans into four distinct categories:
  - **Glioma**
  - **Meningioma**
  - **Pituitary Tumor**
  - **No Tumor**
- Displays real-time prediction confidence metrics and visual feedback.

### 2. Gemini Multi-Modal Validation
- Integrated with Google's **Gemini Vision API**.
- Before passing the image to the main classification model, Gemini analyzes the image to strictly ensure it is a valid "Brain MRI," rejecting inappropriate uploads to maintain clinical integrity.

### 3. Role-Based Access Control (RBAC)
- **Admin**: Holds superuser privileges. Can approve pending doctor/radiologist accounts, suspend users, and effortlessly manage global system settings (e.g., enabling/disabling Gemini API, changing API keys).
- **Doctor**: Can register new patients, upload MRI scans for AI analysis, securely refer patients to specific radiologists, and verify AI predictions.
- **Radiologist**: Receives patient referrals, reviews AI-analyzed scans, and appends professional clinical notes to the scan record.
- **User (Patient)**: Has restricted access limits explicitly tailored to tracking simple personal attributes (pending future expansions).

### 4. Patient & Referral Management
- Centralized creation of Patient profiles with standard clinical info (Medical history, Age, Gender).
- **Referral Engine**: Allows Doctors and Radiologists to refer patients to each other digitally. Doctors have an explicit sandbox—they only see patients they've created or have been referred to.

### 5. Automated Data Pipeline for Retraining
- Medical professionals (Doctors) can review an AI prediction. If confirmed, they "Verify" the scan.
- Verified scans are automatically sorted and duplicated into structured subclass directories (`verified_scans/glioma`, `verified_scans/notumor`, etc.). This builds a clean dataset for continually retraining and improving the underlying neural network in the future.

---

## 🏗️ Tech Stack

- **Backend Framework**: Python (Flask)
- **Database**: SQLite (managed via SQLAlchemy)
- **Machine Learning**: TensorFlow, Keras, NumPy
- **External AI Integrations**: Google Gemini API (`requests`)
- **Frontend Layer**: HTML5, Vanilla CSS, Jinja2 Templating
- **Security**: Werkzeug password hashing, Secure session management.

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.8+ or higher.
- It is highly recommended to use a virtual environment.

### 1. Repository Setup
1. Clone the repository to your local machine.
2. **Download the AI Model**: Because the pre-trained neural network file (`model.h5`) exceeds GitHub's 100MB file limit, it is not included in this repository. 
   - Please download the `model.h5` file from this [Google Drive Link](https://drive.google.com/drive/folders/1T3NhpbYLjci1Sj5Vhx3AmTkVbVyDIzbB).
   - Once downloaded, place the `model.h5` file directly inside the `models/` directory of your cloned project.

### 2. Install Dependencies
Open your terminal and install the required dependencies:
```bash
pip install -r requirements.txt
```
*(Make sure libraries like `Flask`, `Flask-SQLAlchemy`, `tensorflow`, `requests`, and `werkzeug` are successfully installed!)*

### 3. Run the Application
The application handles schema creation and default user seeding implicitly. Simply execute:
```bash
python app.py
```

It should log startup hooks stating it created directories (`uploads`, `verified_scans/..`) and initialized the default admin.

---

## 📖 How to Use

### 1. Default Admin Login
Upon running the app for the very first time, use the auto-generated admin credentials:
- **Username**: `admin`
- **Password**: `admin123`

### 2. Configure System Settings
- Head over to the **Dashboard** -> **Admin Settings**.
- Toggle Gemini API validation **ON** or **OFF**.
- If toggled ON, provide a valid **Gemini API Key**.

### 3. Registering Medical Staff
- Medical staff can fill out the registration form via the `/signup` route.
- A Doctor or Radiologist account is created as **"Pending"** initially.
- The **Admin** must log in and approve the user account before the medical professional can log into the portal.

### 4. Patient Upload Workflow
1. A **Doctor** logs in, goes to "Patients", and adds a **New Patient**.
2. The Doctor goes to "Upload Scan". They select the patient and upload a corresponding Brain MRI image.
3. The image goes through the Gemini validation block (if enabled). Upon passing, the ML model predicts the tumor subset.
4. The scan results are rendered instantly. The doctor/radiologist can now type in detailed remarks, accept/decline the results, and "Verify" the scan to feed the retraining loop.

---

## 📁 Directory Structure
```
├── app.py                # Main Flask Server & Routing logic
├── models/               
│   └── model.h5          # Trained TensorFlow/Keras weights
├── templates/            # HTML Jinja2 Templates (Views)
├── static/               # Assets (CSS styles, Images)
├── uploads/              # Transient storage for uploaded Scans
├── verified_scans/       # Storage for physician-verified scans, used for future ML retraining
├── instance/
│   └── medical_system.db # SQLite Relational Database 
└── requirements.txt      # Python Dependencies
```

---

## ⚙️ Upcoming / Future Enhancements
- Dockerizing the application for simple cloud deployment.
- Integrating real-time chat between Doctors and Radiologists.
- Expanded multi-scan comparative graphing on the frontend.
- Connecting a PostgreSQL or MySQL persistence layer for remote scaling.

*Disclaimer: This software is designed for research, prototyping, and educational purposes. It should not be utilized as the sole deciding factor in a live medical/clinical diagnostic pipeline without rigid regulatory certifications.*
