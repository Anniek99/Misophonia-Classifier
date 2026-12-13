"""Where everything lives. All paths are inside the project folder."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))     # robust_v4/
REPO = os.path.dirname(HERE)                          # the project folder
DATA = os.path.join(REPO, "extra_data")               # downloaded by get_extra_data.py
ESC = os.path.join(DATA, "ESC-50")
SC = os.path.join(DATA, "speech_commands")
FSD = os.path.join(DATA, "fsd")
FSD_META = os.path.join(DATA, "fsdk_meta", "FSDKaggle2019.meta", "train_curated_post_competition.csv")
CACHE = os.path.join(HERE, "cache")
RUNS = os.path.join(HERE, "runs")
HUB = os.path.join(REPO, "tfhub_cache", "9616fd04ec2360621642ef9455b84f4b668e219e")
