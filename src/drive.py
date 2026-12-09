import json
from uuid import uuid4
import eventlet
import eventlet.wsgi
from eventlet.websocket import WebSocketWSGI
from keras.models import load_model
import base64
from io import BytesIO
from pathlib import Path
from PIL import Image
import numpy as np
import cv2

SPEED_LIMIT = 10
MODEL = load_model(Path(__file__).resolve().parents[1] / "runs/vast-20261209T211958Z-02pmfk8y/basic_augmented_nvidia_model.keras", compile=False)
num_outputs = MODEL.output_shape[-1]

def img_preprocess(img):
    img = img[60:135, :, :]
    # The NVIDIA paper recommends YUV rather than RBG
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3,3), 0)
    img = cv2.resize(img, (200, 66))
    img = img/255
    return img

def telemetry(data):
    if not data or not data.get('image'):
        return ['manual', {}]
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)
    image = np.array([image])
    speed = float(data['speed'])

    prediction = MODEL(image, training=False).numpy()[0]
    steering = float(np.clip(prediction[0], -1.0, 1.0))

    if num_outputs > 1:
        throttle = float(np.clip(prediction[1], -1.0, 1.0))
    else:
        throttle = float(np.clip(1.0 - speed / SPEED_LIMIT, -1.0, 1.0))
    return ['steer', {'steering_angle': str(steering), 'throttle': str(throttle)}]


@WebSocketWSGI
def simulator(ws):
    ws.send('0' + json.dumps({'sid': uuid4().hex, 'upgrades': [],
                              'pingInterval': 25000, 'pingTimeout': 60000}))
    print('Simulator connected', flush=True)
    first_command = True
    while (packet := ws.wait()) is not None:
        if packet in ('1', '41'):
            break
        if packet == '2':
            ws.send('3')
        elif packet.startswith('42'):
            event, data = json.loads(packet[2:])
            if event == 'telemetry':
                command = telemetry(data)
                ws.send('42' + json.dumps(command))
                if first_command and command[0] == 'steer':
                    print('First driving command:', command[1], flush=True)
                    first_command = False


if __name__ == '__main__':
    listener = eventlet.listen(('127.0.0.1', 4567))
    print('Driver ready. Select Autonomous Mode in the simulator.', flush=True)
    eventlet.wsgi.server(listener, simulator)
