# 🥔 Potato Disease Classification : Full-Stack Deep Learning & DevOps

Application web complète de détection automatique des maladies foliaires de la pomme de terre (*Early Blight*, *Late Blight*, *Healthy*) à partir d'images, propulsée par **TensorFlow**, **FastAPI**, **React** et conteneurisée avec **Docker**.

---

## 📸 Aperçu de l'application

### Interface utilisateur
![Interface d'accueil](Demo/PagePrincipale.PNG)

### Exemple de diagnostic
![Résultat de prédiction](Demo/Test2.PNG)

---

## 🏗️ Architecture & Stack Technique

* **Deep Learning :** TensorFlow / Keras (classification d'images CNN).
* **Backend API :** Python 3.11, FastAPI, Uvicorn.
* **Frontend :** React, serveur web de production **Nginx**.
* **Conteneurisation :** Docker (builds multi-stage) et orchestration via **Docker Compose**.
* **CI/CD :** GitHub Actions (tests automatisés et validation des builds Docker à chaque push).

```text
Potatose_Disease/
├── backend/              # API FastAPI & modèle TensorFlow 
│   └── Dockerfile
├── frontend/             # Application React & configuration Nginx
│   └── Dockerfile
├── .github/workflows/    # Pipeline CI/CD GitHub Actions
├── Demo/               # Captures d'écran de démonstration
└── docker-compose.yml    # Orchestration multi-conteneurs

