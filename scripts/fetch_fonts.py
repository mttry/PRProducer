#!/usr/bin/env python3
"""Download the open-licence (Google Fonts, OFL) families the renderer was validated with.

Fonts are not redistributed with this repository. Set PRPRODUCER_FONT_ROOT (default
assets/fonts) and run:  python scripts/fetch_fonts.py [family ...]
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'toolkit'))
from prp_config import RENDERER_FONT_ROOT  # noqa: E402

# family -> (directory, files on google/fonts)
FAMILIES = {
    'bebasneue': ('bebasneue', ['BebasNeue-Regular.ttf']),
    'oswald': ('oswald', ['Oswald[wght].ttf']),
    'poppins': ('poppins', ['Poppins-Regular.ttf', 'Poppins-Bold.ttf', 'Poppins-Black.ttf']),
    'roboto': ('roboto', ['Roboto[wdth,wght].ttf']),
    'robotocondensed': ('robotocondensed', ['RobotoCondensed[wght].ttf']),
    'raleway': ('raleway', ['Raleway[wght].ttf']),
    'worksans': ('worksans', ['WorkSans[wght].ttf']),
    'opensans': ('opensans', ['OpenSans[wdth,wght].ttf']),
    'lobster': ('lobster', ['Lobster-Regular.ttf']),
    'dancingscript': ('dancingscript', ['DancingScript[wght].ttf']),
    'comfortaa': ('comfortaa', ['Comfortaa[wght].ttf']),
    'cinzel': ('cinzel', ['Cinzel[wght].ttf']),
    'righteous': ('righteous', ['Righteous-Regular.ttf']),
    'monoton': ('monoton', ['Monoton-Regular.ttf']),
    'archivoblack': ('archivoblack', ['ArchivoBlack-Regular.ttf']),
    'sansation': ('sansation', None),          # not on Google Fonts; place manually
    'sendflowers': ('sendflowers', None),
    'stylescript': ('stylescript', None),
    'leaguescript': ('leaguescript', ['LeagueScript-Regular.ttf']),
    'delagothicone': ('delagothicone', ['DelaGothicOne-Regular.ttf']),
    'barlowcondensed': ('barlowcondensed', ['BarlowCondensed-Regular.ttf']),
}
BASE = 'https://raw.githubusercontent.com/google/fonts/main/ofl/{family}/{name}'


def fetch(family: str, spec) -> None:
    directory, names = spec
    if not names:
        print(f'{family}: no automatic source; place files in {RENDERER_FONT_ROOT / directory}')
        return
    target = RENDERER_FONT_ROOT / directory
    target.mkdir(parents=True, exist_ok=True)
    sources = []
    for name in names:
        url = BASE.format(family=family, name=name)
        path = target / name
        if not path.exists():
            request = urllib.request.Request(url, headers={'User-Agent': 'PRProducer-fonts/1.0'})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
            print('downloaded', path)
        sources.append({'file': name, 'url': url})
    (target / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    licence = target / 'OFL.txt'
    if not licence.exists():
        print(f'{family}: also save the OFL licence as {licence}')


def main() -> None:
    wanted = sys.argv[1:] or sorted(FAMILIES)
    for family in wanted:
        if family not in FAMILIES:
            raise SystemExit(f'unknown family: {family}')
        fetch(family, FAMILIES[family])
    print('font root:', RENDERER_FONT_ROOT)


if __name__ == '__main__':
    main()
