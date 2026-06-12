# Wearable Stress Estimation

ESP32-based wearable prototype for real-time stress estimation using biosensors, Bluetooth Low Energy (BLE), Python, and machine learning.

This project was developed as part of an engineering degree project in Computer Science at Linnaeus University. The goal was to build and evaluate a low-cost wrist-worn wearable system that collects physiological and motion-related sensor data and uses machine learning to estimate whether stress is present or not.

The system combines embedded firmware, BLE communication, Python data collection, feature extraction, machine learning evaluation, and a web-based dashboard for real-time monitoring.

> **Note:** This project is a technical prototype and research project. It is not a medical device and should not be used for clinical stress diagnosis.

<p align="center">
  <img src="img/Prototype_without_case.png" alt="Prototype without case" width="180">
  <img src="img/prototype_external.png" alt="Prototype external case" width="180">
  <img src="img/Prototype_internal.jpg" alt="Prototype internal components" width="180">
  <img src="img/Prototype_wrist.png" alt="Prototype worn on wrist" width="180">
</p>

---

## Overview

The wearable prototype collects sensor data from the wrist and sends it wirelessly to a laptop over BLE. A Python application receives the data, stores it as CSV files, processes the data into feature windows, and evaluates machine learning models for binary stress classification.

The dashboard displays live sensor values, BLE status, session information, and prediction output when the required local model artifacts are available.

Main parts of the system:

1. ESP32 firmware reads sensor values.
2. Sensor data is formatted and transmitted over BLE.
3. Python receives and logs the data locally.
4. Data is processed into 30-second feature windows.
5. Machine learning models classify windows as `stress` or `no_stress`.
6. A Flask dashboard displays live sensor data and prediction output.

<p align="center">
  <img src="img/graphical_abstract.png" alt="Graphical abstract" width="750">
</p>

---

## Features

* ESP32-based wearable prototype
* BLE communication between wearable and laptop
* Sensor integration using analog input and I2C
* GSR, skin temperature, optical RED/IR, and acceleration data collection
* Python-based BLE receiver and CSV logging
* Feature extraction from time-series sensor data
* Machine learning evaluation using SVM, Random Forest, and LSTM
* Flask dashboard for live monitoring
* 3D-printed prototype enclosure
* End-to-end system from hardware to dashboard

---

## Hardware

| Component                         | Purpose                                          |
| --------------------------------- | ------------------------------------------------ |
| Seeed Studio XIAO ESP32S3         | Main microcontroller and BLE transmitter         |
| Grove GSR sensor                  | Measures skin conductance-related changes        |
| MAX30102                          | Collects RED and IR optical pulse-related values |
| NTC thermistor                    | Measures skin temperature                        |
| ADXL345 3-axis accelerometer      | Measures motion and movement-related noise       |
| 3D-printed case                   | Holds the prototype components together          |

---

## Software and Tools

| Area                   | Tools / Technologies           |
| ---------------------- | ------------------------------ |
| Firmware               | C, ESP-IDF                     |
| Wireless communication | Bluetooth Low Energy           |
| Data collection        | Python                         |
| Data processing        | pandas, NumPy                  |
| Machine learning       | scikit-learn, TensorFlow/Keras |
| Dashboard              | Flask, HTML, CSS, JavaScript   |
| Hardware design        | 3D prototype design files      |

---

## Project Structure

```text
wearable-stress-estimation/
├── Stress_Wearable/       # ESP32 firmware project for sensor reading and BLE communication
│   └── main/              # Firmware source files for sensors, ADC, I2C, pulse/BPM, and BLE
├── python_app/            # Python BLE tools for scanning, receiving, and logging wearable data
├── ml/                    # Machine learning workspace
│   └── src/               # Feature extraction, model training, evaluation, and prediction scripts
├── static/                # Dashboard CSS and JavaScript
├── templates/             # Flask HTML templates
├── prototype_designs/     # 3D prototype design and print files
├── img/                   # Project images, diagrams, screenshots, and visual assets
├── app.py                 # Flask dashboard entry point
├── requirements.txt       # Dashboard Python dependencies
└── README.md              # Project overview and setup instructions
```

---

## Sections

* `Stress_Wearable/`: Contains the ESP-IDF firmware for the wearable device.
* `python_app/`: Handles BLE connection, sensor data collection, and local CSV logging.
* `ml/`: Contains scripts for preprocessing data, extracting features, training models, and running predictions.
* `static/` and `templates/`: Provide the web dashboard frontend used by the Flask app.
* `prototype_designs/`: Stores the physical enclosure and prototype design files.
* `img/`: Contains screenshots, diagrams, prototype photos, plots, and other project images.

---

## System Architecture

The system follows an end-to-end pipeline from sensor data collection to stress prediction.

<p align="center">
  <img src="img/system_architecture.png" alt="System architecture" width="800">
</p>

---

## Data Collection

The prototype collects physiological and motion-related signals during two conditions:

* **Baseline:** participant stays calm.
* **Stress task:** participant performs cognitive stress-inducing tasks.

The stress condition used:

* Stroop test
* Timed arithmetic test

The Python receiver stores each incoming BLE message as a CSV row with sensor values, timestamp, session information, and label.

<p align="center">
  <img src="img/sensor_signal_plot.png" alt="Example sensor signal plot" width="800">
</p>

---

## Machine Learning Pipeline

Raw sensor samples are not used directly as model input. Instead, the data is divided into fixed 30-second windows. Statistical features are then extracted from each window.

Examples of extracted features:

* Mean
* Standard deviation
* Minimum
* Maximum
* Range
* Slope

<p align="center">
  <img src="img/ml_pipline.png" alt="Machine learning pipeline" width="600">
</p>

The machine learning pipeline compares:

* Support Vector Machine
* Random Forest
* Long Short-Term Memory

The project used WESAD as a reference dataset and also evaluated models on the data collected from the custom prototype.

---

## Results

### WESAD Model Evaluation

| Model         | Accuracy | Precision | Recall | F1-score |
| ------------- | -------: | --------: | -----: | -------: |
| SVM           |    0.864 |     0.831 |  0.828 |    0.803 |
| Random Forest |    0.851 |     0.813 |  0.784 |    0.771 |
| LSTM          |    0.915 |     0.836 |  0.883 |    0.849 |

The models performed well on the structured WESAD dataset, especially LSTM.

### Prototype Model Evaluation

| Model         | Accuracy | Precision | Recall | F1-score |
| ------------- | -------: | --------: | -----: | -------: |
| SVM           |    0.362 |     0.182 |  0.089 |    0.105 |
| Random Forest |    0.231 |     0.091 |  0.045 |    0.061 |
| LSTM          |    0.433 |     0.300 |  0.233 |    0.250 |

The prototype-specific results were limited because the dataset was small and the sensor data was affected by contact pressure, sensor placement, calibration differences, and movement noise.

The main conclusion is that the complete technical pipeline worked, but more data and better sensor stability are needed for reliable stress classification.

---

## Dashboard

The dashboard is a Flask-based web interface used to monitor the prototype during testing.

It displays:

* BLE connection status
* Current session file
* Number of collected rows
* Latest sensor values
* Stress / no-stress prediction output, when the required local model artifacts are available

The LSTM prediction feature requires locally generated files that are not included in this repository:

```text
ml/models/lstm_model.keras
ml/data/processed/wesad_features.csv
```

These files can be regenerated by running the machine learning pipeline with the required local datasets.

<p align="center">
  <img src="img/dashboard.png" alt="Dashboard" width="800">
</p>

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/RahmatDarwish/wearable-stress-estimation.git
cd wearable-stress-estimation
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
python3 app.py
```

Then open the local dashboard in your browser:

```text
http://127.0.0.1:5000
```

---

## Firmware

The ESP32 firmware is located in:

```text
Stress_Wearable/
```

The firmware is responsible for:

* Initializing sensors
* Reading analog and I2C sensor values
* Formatting sensor data
* Updating BLE characteristics
* Sending sensor messages to the laptop

The ESP32 does not run the machine learning model. It only collects and transmits sensor data. Data processing and prediction are handled on the laptop.

---

## Data and Privacy

Raw participant recordings are not included in this repository because they may contain sensitive physiological data.

The WESAD dataset is also not included. To reproduce the machine learning pipeline, download WESAD separately and place it locally as required by the scripts.

Generated datasets, trained models, and runtime CSV logs are excluded from Git and should be regenerated locally.

---

## Limitations

This project has several limitations:

* The prototype dataset is small.
* Sensor values are sensitive to wrist placement and skin contact.
* MAX30102 RED/IR values are not the same as a validated BVP signal.
* GSR readings depend on stable calibration and contact.
* The system performs prediction on a laptop, not directly on the ESP32.
* The project only performs binary classification: `stress` or `no_stress`.
* The system is not medically validated.

---

## Future Work

Possible improvements:

* Collect more data from more participants.
* Improve the wearable case and sensor contact.
* Use a more stable optical pulse sensor setup.
* Keep calibration consistent across baseline and stress recordings.
* Add signal quality indicators to the dashboard.
* Improve motion-noise handling.
* Tune machine learning models with a larger prototype dataset.
* Evaluate real-time prediction accuracy more thoroughly.
* Test whether parts of the pipeline can run directly on embedded hardware.

---

## What I Learned

This project gave practical experience in:

* Embedded systems development with ESP32
* Sensor integration using analog input and I2C
* Bluetooth Low Energy communication
* Python data collection and CSV logging
* Time-series feature extraction
* Machine learning model training and evaluation
* Flask dashboard development
* Working with noisy real-world sensor data
* Understanding the gap between public datasets and custom hardware data
---

## Authors

Rahmatullah Darwish  
Reza Hassani

Engineering Degree Project in Computer Science  
Linnaeus University, Spring 2026
