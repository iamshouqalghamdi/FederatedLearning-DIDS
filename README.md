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



🔄 Processing Pipeline
1. IoT Data Processing & Privacy Preservation

Raw IoT network traffic is processed locally before being transmitted to edge nodes.

The processing stage includes:

Feature extraction
Data normalization
Dynamic sensitivity assessment
Adaptive Differential Privacy
Privacy-preserving data transformation

Min-Max normalization is applied to standardize feature values, while adaptive privacy mechanisms introduce noise according to feature sensitivity.

This reduces privacy exposure while preparing the data for downstream intrusion detection.

2. Edge-Based Intrusion Detection

Edge nodes perform local intrusion detection using a hybrid deep learning architecture.

The proposed model combines:

1D-CNN for spatial/local traffic patterns
GRU for sequential and temporal patterns
Autoencoder for anomaly and previously unseen attack detection

The predictions from these models are combined through a decision fusion mechanism.

3. Federated Active Learning

The system uses Active Learning to identify the most informative unlabeled samples.

The query strategy considers:

Uncertainty
Diversity
Model disagreement
Privacy risk

Selected samples can then be prioritized for annotation, reducing the dependency on large labeled datasets.

4. Federated Learning

Instead of transferring raw IoT data to a central server, participating edge nodes train models locally.

Only model updates are exchanged and aggregated to create an improved global model.

This enables collaborative learning while keeping raw data at the local level.

5. Evaluation Framework

The final stage evaluates the proposed framework across multiple dimensions:

Detection Performance
Accuracy
Precision
Recall
F1-Score
False Positive Rate
False Negative Rate
Detection Rate
Privacy
Privacy budget
Privacy–utility trade-off
Information leakage
Efficiency
Inference latency
Throughput
CPU and memory usage
Communication overhead
Energy consumption
Active Learning
Query efficiency
Annotation budget utilization
Sample reduction
Convergence
Adaptation performance
Scalability
Number of participating edge nodes
Network size
Communication overhead
Training scalability

👩‍💻 My Contributions

My main contributions to the project focused on IoT data processing, privacy preservation, and system evaluation.

Stage 1 — IoT Data Processing & Privacy Preservation

Responsible for the IoT data processing layer, including:

Data preprocessing
Feature extraction
Data normalization
Adaptive Differential Privacy
Dynamic sensitivity assessment
Preparing privacy-preserved data for edge processing
Stage 5 — Evaluation Framework

Responsible for the evaluation and performance analysis framework, including:

Defining evaluation metrics
Measuring detection performance
Evaluating privacy-related performance
Analyzing computational efficiency
Evaluating Active Learning performance
Generating experimental results and visualizations
🧰 Technologies & Tools

The project uses a combination of machine learning, deep learning, federated learning, and data-processing technologies.

Programming & Data Processing
Python
NumPy
Pandas
Scikit-learn
Deep Learning
TensorFlow / TensorFlow Lite
PyTorch
1D-CNN
GRU
Autoencoder
Federated Learning & Privacy
Flower
PySyft
Differential Privacy
DP-SGD
Evaluation & Visualization
Matplotlib
Plotly
Weights & Biases
Jupyter Notebook
Deployment & Infrastructure
Docker
PostgreSQL
Redis
Kubernetes
📊 Results

The experimental evaluation demonstrated strong detection performance across the tested configurations.

The proposed full system combining CNN + GRU + Autoencoder + Decision Fusion achieved:

Configuration	Accuracy	F1-Score	Model Size
Full System	99.98%	99.98%	0.74 MB
CNN Only	99.98%	99.98%	0.37 MB
GRU Only	99.94%	99.92%	0.35 MB
Autoencoder Only	99.39%	99.39%	0.02 MB

The baseline 1D-CNN evaluation also reported a detection rate of approximately 99.99%, with very low false-positive and false-negative rates on the test dataset.

🔐 Privacy Preservation

Privacy is a core component of the proposed framework.

The system applies privacy-preserving mechanisms before sensitive IoT data leaves the local environment.

The framework incorporates:

Adaptive Differential Privacy
Local data processing
Privacy-aware Active Learning
Federated model training
Secure model aggregation

The objective is to balance privacy, detection accuracy, and computational efficiency.

🚀 Key Features
Distributed intrusion detection
Privacy-preserving IoT data processing
Hybrid CNN-GRU-Autoencoder architecture
Federated Learning
Active Learning
Adaptive Differential Privacy
Edge-based processing
Comprehensive performance evaluation
Resource-aware design for IoT environments
📚 Project Type

Graduation Project / Final Year Project

This project was developed as an academic research and implementation project focused on cybersecurity, IoT, edge computing, machine learning, and privacy-preserving distributed systems.

👥 Team

This project was developed collaboratively as a graduation project.

Each team member contributed to different components of the proposed framework, including system architecture, machine learning, federated learning, privacy preservation, implementation, and evaluation.

⚠️ Note

This repository contains an academic implementation and research prototype. Some datasets, trained models, or large generated files may not be included in the repository due to size, privacy, or reproducibility considerations.
