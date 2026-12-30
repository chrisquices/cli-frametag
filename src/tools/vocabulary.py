"""Assign normalized booru tags to the same categories across both models."""
import csv
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT/'src'/'models'
NAMES = {'pixai': 'pixai-tagger-v1.0', 'wd': 'wd-eva02-large-tagger-v3'}
WD_CATEGORIES = {'0': 'general', '4': 'character', '9': 'rating'}
WD_RATINGS = {'general': 'rating:g', 'sensitive': 'rating:s',
              'questionable': 'rating:q', 'explicit': 'rating:e'}


def normalize(name):
    # Preserve booru punctuation such as ^_^, double underscores and qualifiers.
    return '_'.join(unicodedata.normalize('NFC',name).lower().split())


def pixai_vocabulary():
    data = json.loads((MODELS/NAMES['pixai']/'tags.json').read_bytes())
    index = 0
    for category in data['categories']:
        if category['offset'] != index or len(category['tags']) != category['count']:
            raise ValueError('PixAI tag offsets do not match category sizes')
        for tag in category['tags']:
            yield category['name'], normalize(tag)
            index += 1


def vocabulary(name):
    if name == 'pixai':
        yield from pixai_vocabulary()
        return

    # A shared tag must stay in its PixAI category even when only WD scores it.
    categories = {tag: category for category, tag in pixai_vocabulary()}
    with (MODELS/NAMES[name]/'selected_tags.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            category = WD_CATEGORIES[row['category']]
            tag = normalize(row['name'])
            if category == 'rating':
                tag = WD_RATINGS[tag]
            yield categories.get(tag, category), tag
