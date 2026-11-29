# Behavioral Cloning: Autonomous Driving in a Simulator

A convolutional neural network that learns to steer a car **end-to-end from camera images**. We drove a car manually in the Udacity self-driving car simulator, recorded the camera frames together with the steering angle, trained a Keras model to predict the angle from a single image, then let the model drive the car on its own in autonomous mode.

## How it works

1. **Data collection**: the simulator records three cameras (center, left, right) plus steering, throttle and speed into `driving_log.csv`.
2. **Preprocessing** (`utils.py`): crop the sky and hood, resize to 66×200, convert RGB → YUV.
3. **Augmentation** (training only): random choice of left/right camera with a steering correction, horizontal flips, random translations, random shadows and brightness changes. This teaches the model to recover when it drifts off-center.
4. **Model** (`model.py`): an NVIDIA PilotNet-style CNN:

   | Layer | Output |
   |---|---|
   | Normalization (`x/127.5 − 1`) | 66×200×3 |
   | Conv 5×5, 24, stride 2 + ReLU | |
   | Conv 5×5, 36, stride 2 + ReLU | |
   | Conv 5×5, 48, stride 2 + ReLU | |
   | Conv 3×3, 64 + ReLU (×2) | |
   | Flatten → Dense 100 → Dropout 0.2 → Dense 50 → Dropout 0.2 → Dense 10 → Dense 1 | steering angle |

   Trained with MSE loss and Adam, using a batch generator so the full image set never has to fit in memory.
5. **Driving** (`drive.py`): a small Flask-SocketIO server receives telemetry frames from the simulator, predicts the steering angle, and sends back steering plus a speed-dependent throttle.

## Usage

```bash
pip install -r requirements.txt   # TensorFlow/Keras 2.10, OpenCV, Flask-SocketIO

# Train (expects data/driving_log.csv and data/IMG/ from the simulator)
python model.py -d data -n 10 -b 128

# Drive: start the server, then open the simulator in Autonomous mode
python drive.py -m model/model-010.h5
```

A trained checkpoint is included in `model/model-010.h5`. The simulator binary and the recorded dataset are not part of this repository. The simulator is available from [Udacity's self-driving-car-sim](https://github.com/udacity/self-driving-car-sim).

## Credits

Team project for the *Machine Learning* course at the School of Computing (RAF), Belgrade. Authors: Vasilije Lupšić and Luka Savić. The simulator I/O and preprocessing helpers follow the course's starter template.
