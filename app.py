import json
import logging
import re
import sys
import warnings

import joblib
from flask import Flask, request, jsonify, Response
import numpy as np
from prometheus_client import Counter, generate_latest, CONTENT_TYPE_LATEST


# Logs en JSON por stdout: GKE/Cloud Logging lee el campo "severity" y asigna
# el nivel correcto (si se escribe en stderr sin formato, todo aparece como ERROR).
ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;]*m')  # werkzeug colorea algunos mensajes


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "severity": record.levelname,
            "message": ANSI_ESCAPE.sub('', record.getMessage()),
            "logger": record.name,
        }, ensure_ascii=False)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler])
logger = logging.getLogger("mlops-api")

# El modelo se entrenó con un DataFrame y aquí recibe un array: sklearn avisa en
# cada predicción por stderr, y GKE lo registraría como ERROR.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Métrica Prometheus: número de predicciones por especie
PREDICTION_COUNTER = Counter(
    'iris_prediction_count',
    'Contador de predicciones del modelo Iris por especie',
    ['species']
)

# Cargar el modelo entrenado
try:
    model = joblib.load('model.pkl')
except FileNotFoundError:
    logger.error("'model.pkl' no encontrado. Por favor, asegúrate de haber ejecutado el script de entrenamiento.")
    model = None

# Inicializar la aplicación Flask
app = Flask(__name__)


@app.route('/metrics')
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Modelo no cargado. Por favor, entrene el modelo primero.'}), 500

    try:
        # Obtener los datos de la petición en formato JSON
        data = request.get_json(force=True)
        features = np.array(data['features']).reshape(1, -1)

        # Realizar la predicción
        prediction = model.predict(features)
        prediction_int = int(prediction[0])

        # Mapear el resultado numérico a una especie
        species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
        predicted_species = species_map.get(prediction_int, 'unknown')

        # Incrementar el contador para la especie predicha
        PREDICTION_COUNTER.labels(species=predicted_species).inc()

        logger.info("Prediccion: features=%s -> %s (%d)", data['features'], predicted_species, prediction_int)
        return jsonify({'prediction': prediction_int, 'species': predicted_species})
    except Exception as e:
        logger.warning("Peticion de prediccion invalida: %s", e)
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    logger.info("Iniciando API en puerto 5000...")
    app.run(host='0.0.0.0', port=5000)
