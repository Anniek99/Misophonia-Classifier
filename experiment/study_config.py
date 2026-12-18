"""Settings for the human study. Change sounds here, nowhere else.

Each sound uses one video pair from the Sound-Swapped Video database (https://osf.io/3ysfh/).
Download the "_P" file (the calming video, with the trigger sound already on it) for each one
below and put it in experiment/videos/.
"""

# The four study sounds: name -> video number in the database.
SOUNDS = {
    "chewing": "Vid17",        # wet chewing      / calming video: draining a towel
    "gulping": "Vid18",        # gulping water    / calming video: stirring a stick in water
    "sniffling": "Vid08",      # sniffling        / calming video: sweeping with a broom
    "pen_clicking": "Vid20",   # clicking a pen   / calming video: bike wheel spinning
}

# Practice rounds use a different sound so the real sounds stay new. Not scored.
PRACTICE = "Vid09"             # fork scraping    / calming video: turning a faucet

# The four ways each sound is played. Delay = how long after the sound the picture starts.
# None means sound alone: the glasses stay black.
CONDITIONS = {
    "alone": None,
    "sync": 0,
    "late500": 500,
    "late1000": 1000,
}

LEAD_SEC = 1.0          # black and silent before every round starts
TAIL_SEC = 0.7          # black and silent after every round ends
BREAK_SEC = 10          # shortest rest between rounds
VIDEO_SIZE = (1280, 720)
FPS = 30
