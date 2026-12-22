# Slither IO reinforcement learning [Python]

Using Deep Q-Learning for creating a slither io ai.
![Example-image](https://github.com/Robert-Porada/Slither-IO-reinforcement-learning/blob/main/readme_resource/1.png)
## Requirements
* You have Python 3.11.6 installed
* You have met the requirements in the requirements.txt file
## Usage
* Train a new model: `python scripts/train.py`
* Test a saved model: `python scripts/evaluate.py --model models/model_9_256_256_4.pth`
* Play the game yourself: `python scripts/play_manual.py` (arrow keys / A,D to steer, Space to boost, ESC to quit) — same engine, hunger and orb setup the agent trains on

## Bibliography
* Game code by [Code with Jango](https://www.youtube.com/@CodeWithJango) in [Programming Slither.io in Python](https://www.youtube.com/watch?v=hVR9S_ucIIQ&list=PLAHuYeKGeprmeOtMUln1oapvEiLjIhD3h) series.
* RL code by [Patrick Loeber
](https://www.youtube.com/@patloeber/search?query=snake)