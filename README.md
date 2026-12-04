# Car Mileage (MPG) Prediction: Indian Cars

A machine learning project that predicts a car's fuel mileage (km/l) from its specifications, using Python, scikit-learn and Flask.

## Dataset
`indian_cars.csv` holds 118 car variants from 12 manufacturers, with no missing values.

| Column | Description |
|---|---|
| `make` | Manufacturer |
| `model` | Model and variant |
| `engine_cc` | Engine capacity (cc) |
| `cylinders` | Number of cylinders |
| `power_bhp` | Power (bhp) |
| `kerb_weight_kg` | Kerb weight (kg) |
| `fuel` | Petrol (83), Diesel (25), CNG (10) |
| `transmission` | Manual (82), Automatic (36) |
| `gears` | Number of gears (CVT/IVT variants are listed as 1) |
| `mileage_kmpl` | **Target:** mileage, 12.10 to 35.60 (CNG figures are usually quoted in km/kg) |

## Tech Stack
- Python
- pandas 2.3.3, NumPy 2.3.3
- scikit-learn 1.8.0
- Flask 3.1.3
- Gunicorn / Waitress (production servers)

## Installation
```bash
git clone <your-repository-url>
cd <repository-folder>
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run the App
These commands assume the Flask object is named `app` inside `app.py`. Change them if your names differ.

```bash
python app.py                              # development (if app.py calls app.run)
waitress-serve --port=8000 app:app         # production, Windows or Linux
gunicorn app:app                           # production, Linux or macOS
```

## Unit Note
The dataset uses km/l. To convert to US MPG, multiply by 2.352.

## Author
Gokulraj M ([LinkedIn](https://www.linkedin.com/in/gokulrajm007))
