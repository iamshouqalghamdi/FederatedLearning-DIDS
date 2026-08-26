# DIDS-FAL: Privacy-Preserving Distributed Intrusion Detection System for IoT

A distributed intrusion detection framework designed for heterogeneous IoT and edge computing environments. The proposed system integrates Hybrid Deep Learning, Federated Learning, Active Learning, and Adaptive Differential Privacy to provide accurate, privacy-preserving, and scalable intrusion detection.

---

## 📌 Overview

The rapid growth of IoT devices has introduced significant cybersecurity challenges, including privacy risks, high communication overhead, limited computational resources, and difficulties in detecting evolving attacks.

Traditional centralized Intrusion Detection Systems (IDS) require raw IoT traffic to be transmitted to centralized servers, which can increase latency, bandwidth consumption, and privacy exposure.

**DIDS-FAL** addresses these challenges by moving data processing and detection closer to IoT devices and edge nodes while enabling collaborative model improvement through Federated Learning.

The framework combines:

- Distributed Intrusion Detection
- Hybrid Deep Learning
- Federated Learning
- Federated Active Learning
- Adaptive Differential Privacy
- Edge Computing
- Privacy-Preserving Data Processing

---

## 🎯 Objectives

The main objectives of the project are to:

- Develop a distributed intrusion detection framework for IoT environments.
- Detect both known and evolving cyber threats.
- Preserve sensitive IoT data during processing and collaborative learning.
- Reduce the amount of labeled data required through Active Learning.
- Enable collaborative model training without sharing raw data.
- Evaluate the system in terms of detection performance, privacy, efficiency, and scalability.
- Support deployment in resource-constrained edge environments.

---

## 🏗️ System Architecture

The proposed framework follows a distributed architecture consisting of multiple processing stages:

```text
┌─────────────────────┐
│     IoT Devices     │
│                     │
│ Data Generation     │
│ Feature Extraction  │
│ Normalization       │
│ Privacy Preservation│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│     Edge Nodes      │
│                     │
│ Hybrid Deep Learning│
│ Local Detection     │
│ Active Learning     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Federated Learning  │
│                     │
│ Secure Aggregation  │
│ Global Model Update │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Central Server    │
│                     │
│ Model Coordination  │
│ Active Learning     │
│ Performance Analysis│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│    Evaluation       │
│                     │
│ Accuracy / F1       │
│ Privacy / Efficiency│
│ Scalability         │
└─────────────────────┘
```
Note: The architecture above represents the proposed research framework described in the graduation project report. It should not be interpreted as a representation of fully implemented software components unless corresponding implementation files are provided in this repository.

# 👩‍💻 My Contributions

My main contributions to the project focused on **IoT data processing, privacy preservation, and system evaluation**.

### Stage 1 — IoT Data Processing & Privacy Preservation

Responsible for the **IoT data processing layer**, including:

* Data preprocessing
* Feature extraction
* Data normalization
* Adaptive Differential Privacy
* Dynamic sensitivity assessment
* Preparing privacy-preserved data for edge processing

### Stage 5 — Evaluation Framework

Responsible for the **evaluation and performance analysis framework**, including:

* Defining evaluation metrics
* Measuring detection performance
* Evaluating privacy-related performance
* Analyzing computational efficiency
* Evaluating Active Learning performance
* Generating experimental results and visualizations

---

# 🧰 Technologies & Tools

The project uses a combination of **machine learning, deep learning, federated learning, and data-processing technologies**.

### 🐍 Programming & Data Processing

* Python
* NumPy
* Pandas
* Scikit-learn

### 🧠 Deep Learning

* TensorFlow / TensorFlow Lite
* PyTorch
* 1D-CNN
* GRU
* Autoencoder

### 🔐 Federated Learning & Privacy

* Flower
* PySyft
* Differential Privacy
* DP-SGD

### 📊 Evaluation & Visualization

* Matplotlib
* Plotly
* Weights & Biases
* Jupyter Notebook

### 🚀 Deployment & Infrastructure

* Docker
* PostgreSQL
* Redis
* Kubernetes

---

# 📊 Results

The experimental evaluation demonstrated **strong detection performance** across the tested configurations.

The proposed full system, combining **CNN + GRU + Autoencoder + Decision Fusion**, achieved:

| Configuration    |   Accuracy |   F1-Score | Model Size |
| ---------------- | ---------: | ---------: | ---------: |
| **Full System**  | **99.98%** | **99.98%** |    0.74 MB |
| CNN Only         |     99.98% |     99.98% |    0.37 MB |
| GRU Only         |     99.94% |     99.92% |    0.35 MB |
| Autoencoder Only |     99.39% |     99.39% |    0.02 MB |

> **Note:** The baseline 1D-CNN evaluation also reported a detection rate of approximately **99.99%**, with very low false-positive and false-negative rates on the test dataset.

---

# 🔐 Privacy Preservation

Privacy is a **core component** of the proposed framework.

The system applies privacy-preserving mechanisms before sensitive IoT data leaves the local environment.

The framework incorporates:

* 🔒 Adaptive Differential Privacy
* 🏠 Local data processing
* 🎯 Privacy-aware Active Learning
* 🤝 Federated model training
* 🔐 Secure model aggregation

The primary objective is to achieve a balance between:

**Privacy ↔ Detection Accuracy ↔ Computational Efficiency**

---

# 🚀 Key Features

* Distributed intrusion detection
* Privacy-preserving IoT data processing
* Hybrid CNN-GRU-Autoencoder architecture
* Federated Learning
* Active Learning
* Adaptive Differential Privacy
* Edge-based processing
* Comprehensive performance evaluation
* Resource-aware design for IoT environments

---

# 📚 Project Type

**Graduation Project / Final Year Project**

This project was developed as an **academic research and implementation project** focused on:

* Cybersecurity
* Internet of Things (IoT)
* Edge Computing
* Machine Learning
* Privacy-Preserving Distributed Systems

---

# 👥 Team

This project was developed collaboratively as a **graduation project**.

Each team member contributed to different components of the proposed framework, including:

* System architecture
* Machine learning
* Federated learning
* Privacy preservation
* Implementation
* Evaluation

---

# ⚠️ Note

This repository contains an **academic implementation and research prototype**.

Some datasets, trained models, or large generated files may not be included in the repository due to:

* File size limitations
* Privacy considerations
* Reproducibility considerations

> **Note:** Some directories may contain additional implementation files depending on the final project version.

---

# 📄 License

This project is intended for **academic and educational purposes**.
