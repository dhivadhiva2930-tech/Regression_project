# Car Price Prediction Flask Project

## Steps

1. Keep your dataset file named `train.csv` in this project folder.

2. Install libraries:

```bash
pip install -r requirements.txt
```

3. Create the pickle file:

```bash
python train_model.py
```

4. Run Flask app:

```bash
python app.py
```

5. Open this URL in browser:

```text
http://127.0.0.1:5000/
```

## Model Details

Target column:

```text
current price
```

Dropped columns:

```text
v.id
current price
```

Input columns:

```text
on road old
on road now
years
km
rating
condition
economy
top speed
hp
torque
```