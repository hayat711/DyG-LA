import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
preprocess_script = os.path.join(script_dir, 'preprocess_data.py')

for name in ['wikipedia', 'reddit', 'mooc', 'lastfm', 'myket', 'enron', 'SocialEvo',
             'uci', 'Flights', 'CanParl', 'USLegis', 'UNtrade', 'UNvote', 'Contacts']:
    os.system(f'{sys.executable} "{preprocess_script}" --dataset_name {name}')
