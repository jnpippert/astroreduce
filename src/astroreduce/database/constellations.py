"""Stick figures of the well-known constellations (Sternbilder).

Star positions are J2000 RA (h m s) / Dec (° ′), rounded to the arcminute -
plenty for a sky overview. Each figure is a list of polylines of star keys.
"""

import numpy as np

# key: (RA "h m s", Dec "±d m")
_STARS = {
    # Orion
    "ori_a": ("05 55 10", "+07 24"), "ori_b": ("05 14 32", "-08 12"), "ori_g": ("05 25 08", "+06 21"),
    "ori_d": ("05 32 00", "-00 18"), "ori_e": ("05 36 13", "-01 12"), "ori_z": ("05 40 46", "-01 57"),
    "ori_k": ("05 47 45", "-09 40"), "ori_l": ("05 35 08", "+09 56"),
    # Ursa Major
    "uma_a": ("11 03 44", "+61 45"), "uma_b": ("11 01 51", "+56 23"), "uma_g": ("11 53 50", "+53 42"),
    "uma_d": ("12 15 26", "+57 02"), "uma_e": ("12 54 02", "+55 58"), "uma_z": ("13 23 56", "+54 56"),
    "uma_h": ("13 47 32", "+49 19"),
    # Ursa Minor
    "umi_a": ("02 31 49", "+89 16"), "umi_d": ("17 32 13", "+86 35"), "umi_e": ("16 45 58", "+82 02"),
    "umi_z": ("15 44 04", "+77 48"), "umi_b": ("14 50 42", "+74 09"), "umi_g": ("15 20 44", "+71 50"),
    "umi_h": ("16 17 30", "+75 45"),
    # Cassiopeia
    "cas_b": ("00 09 11", "+59 09"), "cas_a": ("00 40 30", "+56 32"), "cas_g": ("00 56 43", "+60 43"),
    "cas_d": ("01 25 49", "+60 14"), "cas_e": ("01 54 24", "+63 40"),
    # Cepheus
    "cep_a": ("21 18 35", "+62 35"), "cep_b": ("21 28 40", "+70 34"), "cep_g": ("23 39 21", "+77 38"),
    "cep_i": ("22 49 41", "+66 12"), "cep_z": ("22 10 51", "+58 12"),
    # Draco
    "dra_g": ("17 56 36", "+51 29"), "dra_b": ("17 30 26", "+52 18"), "dra_x": ("17 53 32", "+56 52"),
    "dra_n": ("17 32 16", "+55 11"), "dra_d": ("19 12 33", "+67 40"), "dra_e": ("19 48 10", "+70 16"),
    "dra_z": ("17 08 47", "+65 43"), "dra_h": ("16 23 59", "+61 31"), "dra_t": ("16 01 53", "+58 34"),
    "dra_i": ("15 24 56", "+58 58"), "dra_a": ("14 04 23", "+64 23"), "dra_k": ("12 33 29", "+69 47"),
    "dra_l": ("11 31 24", "+69 20"),
    # Cygnus
    "cyg_a": ("20 41 26", "+45 17"), "cyg_g": ("20 22 14", "+40 15"), "cyg_b": ("19 30 43", "+27 58"),
    "cyg_e": ("20 46 13", "+33 58"), "cyg_d": ("19 44 58", "+45 08"), "cyg_z": ("21 12 56", "+30 14"),
    # Lyra
    "lyr_a": ("18 36 56", "+38 47"), "lyr_e": ("18 44 20", "+39 40"), "lyr_z": ("18 44 46", "+37 36"),
    "lyr_d": ("18 54 30", "+36 54"), "lyr_g": ("18 58 56", "+32 41"), "lyr_b": ("18 50 05", "+33 22"),
    # Aquila
    "aql_a": ("19 50 47", "+08 52"), "aql_g": ("19 46 16", "+10 37"), "aql_b": ("19 55 19", "+06 24"),
    "aql_d": ("19 25 30", "+03 07"), "aql_z": ("19 05 25", "+13 52"), "aql_t": ("20 11 18", "-00 49"),
    "aql_l": ("19 06 15", "-04 53"),
    # Delphinus
    "del_a": ("20 39 38", "+15 55"), "del_b": ("20 37 33", "+14 36"), "del_g": ("20 46 39", "+16 07"),
    "del_d": ("20 43 27", "+15 04"), "del_e": ("20 33 13", "+11 18"),
    # Hercules
    "her_p": ("17 15 03", "+36 49"), "her_h": ("16 42 54", "+38 55"), "her_z": ("16 41 17", "+31 36"),
    "her_e": ("17 00 17", "+30 56"), "her_b": ("16 30 13", "+21 29"), "her_d": ("17 15 02", "+24 50"),
    "her_a": ("17 14 39", "+14 23"),
    # Corona Borealis
    "crb_t": ("15 32 56", "+31 22"), "crb_b": ("15 27 50", "+29 06"), "crb_a": ("15 34 41", "+26 43"),
    "crb_g": ("15 42 45", "+26 18"), "crb_d": ("15 49 36", "+26 04"), "crb_e": ("15 57 35", "+26 53"),
    # Bootes
    "boo_a": ("14 15 40", "+19 11"), "boo_e": ("14 44 59", "+27 04"), "boo_d": ("15 15 30", "+33 19"),
    "boo_b": ("15 01 57", "+40 23"), "boo_g": ("14 32 05", "+38 18"), "boo_r": ("14 31 50", "+30 22"),
    "boo_h": ("13 54 41", "+18 24"),
    # Ophiuchus
    "oph_a": ("17 34 56", "+12 34"), "oph_b": ("17 43 28", "+04 34"), "oph_k": ("16 57 40", "+09 22"),
    "oph_d": ("16 14 21", "-03 42"), "oph_e": ("16 18 19", "-04 42"), "oph_z": ("16 37 10", "-10 34"),
    "oph_h": ("17 10 23", "-15 43"),
    # Andromeda
    "and_a": ("00 08 23", "+29 05"), "and_d": ("00 39 20", "+30 52"), "and_b": ("01 09 44", "+35 37"),
    "and_g": ("02 03 54", "+42 20"), "and_m": ("00 56 45", "+38 30"), "and_n": ("00 49 49", "+41 05"),
    # Pegasus
    "peg_a": ("23 04 46", "+15 12"), "peg_b": ("23 03 46", "+28 05"), "peg_g": ("00 13 14", "+15 11"),
    "peg_e": ("21 44 11", "+09 52"), "peg_z": ("22 41 28", "+10 50"), "peg_t": ("22 10 12", "+06 12"),
    "peg_h": ("22 43 00", "+30 13"),
    # Perseus
    "per_a": ("03 24 19", "+49 52"), "per_b": ("03 08 10", "+40 57"), "per_d": ("03 42 55", "+47 47"),
    "per_e": ("03 57 51", "+40 01"), "per_z": ("03 54 08", "+31 53"), "per_g": ("03 04 48", "+53 30"),
    "per_h": ("02 50 42", "+55 54"), "per_r": ("03 05 11", "+38 50"),
    # Auriga
    "aur_a": ("05 16 41", "+46 00"), "aur_b": ("05 59 32", "+44 57"), "aur_t": ("05 59 43", "+37 13"),
    "aur_i": ("04 56 60", "+33 10"), "tau_b": ("05 26 18", "+28 36"),
    # Taurus
    "tau_a": ("04 35 55", "+16 31"), "tau_z": ("05 37 39", "+21 09"), "tau_t": ("04 28 40", "+15 52"),
    "tau_g": ("04 19 48", "+15 38"), "tau_d": ("04 22 56", "+17 33"), "tau_e": ("04 28 37", "+19 11"),
    "tau_l": ("04 00 41", "+12 29"), "tau_o": ("03 24 49", "+09 02"),
    # Gemini
    "gem_a": ("07 34 36", "+31 53"), "gem_b": ("07 45 19", "+28 02"), "gem_g": ("06 37 43", "+16 24"),
    "gem_e": ("06 43 56", "+25 08"), "gem_d": ("07 20 07", "+21 59"), "gem_m": ("06 22 58", "+22 31"),
    "gem_h": ("06 14 53", "+22 30"), "gem_z": ("07 04 07", "+20 34"),
    # Canis Major / Minor
    "cma_a": ("06 45 09", "-16 43"), "cma_b": ("06 22 42", "-17 57"), "cma_d": ("07 08 23", "-26 24"),
    "cma_e": ("06 58 38", "-28 58"), "cma_h": ("07 24 06", "-29 18"), "cma_g": ("07 03 45", "-15 38"),
    "cma_o": ("07 03 01", "-23 50"), "cma_z": ("06 20 19", "-30 04"),
    "cmi_a": ("07 39 18", "+05 13"), "cmi_b": ("07 27 09", "+08 17"),
    # Lepus
    "lep_a": ("05 32 44", "-17 49"), "lep_b": ("05 28 15", "-20 46"), "lep_e": ("05 05 28", "-22 22"),
    "lep_m": ("05 12 56", "-16 12"), "lep_d": ("05 51 19", "-20 53"), "lep_g": ("05 44 28", "-22 27"),
    # Cancer
    "cnc_b": ("08 16 31", "+09 11"), "cnc_d": ("08 44 41", "+18 09"), "cnc_g": ("08 43 17", "+21 28"),
    "cnc_i": ("08 46 42", "+28 46"), "cnc_a": ("08 58 29", "+11 51"),
    # Leo
    "leo_a": ("10 08 22", "+11 58"), "leo_g": ("10 19 58", "+19 50"), "leo_d": ("11 14 06", "+20 31"),
    "leo_b": ("11 49 04", "+14 34"), "leo_t": ("11 14 14", "+15 26"), "leo_h": ("10 07 20", "+16 46"),
    "leo_z": ("10 16 41", "+23 25"), "leo_m": ("09 52 46", "+26 00"), "leo_e": ("09 45 51", "+23 46"),
    # Virgo
    "vir_a": ("13 25 12", "-11 10"), "vir_g": ("12 41 40", "-01 27"), "vir_e": ("13 02 11", "+10 58"),
    "vir_d": ("12 55 36", "+03 24"), "vir_b": ("11 50 42", "+01 46"), "vir_h": ("12 19 54", "-00 40"),
    "vir_z": ("13 34 42", "-00 36"),
    # Libra
    "lib_a": ("14 50 53", "-16 02"), "lib_b": ("15 17 00", "-09 23"), "lib_s": ("15 04 04", "-25 17"),
    "lib_g": ("15 35 32", "-14 47"),
    # Scorpius
    "sco_a": ("16 29 24", "-26 26"), "sco_b": ("16 05 26", "-19 48"), "sco_d": ("16 00 20", "-22 37"),
    "sco_p": ("15 58 51", "-26 07"), "sco_s": ("16 21 11", "-25 36"), "sco_t": ("16 35 53", "-28 13"),
    "sco_e": ("16 50 10", "-34 18"), "sco_m": ("16 51 52", "-38 03"), "sco_z": ("16 54 35", "-42 22"),
    "sco_h": ("17 12 09", "-43 14"), "sco_th": ("17 37 19", "-43 00"), "sco_i": ("17 47 35", "-40 08"),
    "sco_k": ("17 42 29", "-39 02"), "sco_l": ("17 33 36", "-37 06"),
    # Sagittarius (teapot)
    "sgr_e": ("18 24 10", "-34 23"), "sgr_d": ("18 20 60", "-29 50"), "sgr_l": ("18 27 58", "-25 25"),
    "sgr_g": ("18 05 48", "-30 25"), "sgr_s": ("18 55 16", "-26 18"), "sgr_ph": ("18 45 39", "-26 59"),
    "sgr_t": ("19 06 56", "-27 40"), "sgr_z": ("19 02 37", "-29 53"),
    # Capricornus
    "cap_a": ("20 18 03", "-12 33"), "cap_b": ("20 21 01", "-14 47"), "cap_ps": ("20 46 06", "-25 16"),
    "cap_o": ("20 51 50", "-26 55"), "cap_z": ("21 26 40", "-22 25"), "cap_g": ("21 40 05", "-16 40"),
    "cap_d": ("21 47 02", "-16 08"),
    # Aries, Triangulum
    "ari_a": ("02 07 10", "+23 28"), "ari_b": ("01 54 38", "+20 48"), "ari_g": ("01 53 32", "+19 18"),
    "ari_41": ("02 50 00", "+27 16"),
    "tri_a": ("01 53 05", "+29 35"), "tri_b": ("02 09 33", "+34 59"), "tri_g": ("02 17 19", "+33 51"),
    # Corvus
    "crv_g": ("12 15 48", "-17 33"), "crv_d": ("12 29 52", "-16 31"), "crv_b": ("12 34 23", "-23 24"),
    "crv_e": ("12 10 07", "-22 37"),
    # Crux, Centaurus pointers
    "cru_a": ("12 26 36", "-63 06"), "cru_b": ("12 47 43", "-59 41"), "cru_g": ("12 31 10", "-57 07"),
    "cru_d": ("12 15 09", "-58 45"),
    "cen_a": ("14 39 36", "-60 50"), "cen_b": ("14 03 49", "-60 22"),
}

FIGURES = {
    "Orion": [
        ["ori_l", "ori_a", "ori_z", "ori_e", "ori_d", "ori_g", "ori_l"],
        ["ori_a", "ori_g"],
        ["ori_z", "ori_k", "ori_b", "ori_d"],
    ],
    "Ursa Major": [["uma_h", "uma_z", "uma_e", "uma_d", "uma_a", "uma_b", "uma_g", "uma_d"]],
    "Ursa Minor": [["umi_a", "umi_d", "umi_e", "umi_z", "umi_b", "umi_g", "umi_h", "umi_z"]],
    "Cassiopeia": [["cas_b", "cas_a", "cas_g", "cas_d", "cas_e"]],
    "Cepheus": [["cep_a", "cep_b", "cep_g", "cep_i", "cep_z", "cep_a", "cep_i"]],
    "Draco": [
        ["dra_g", "dra_b", "dra_n", "dra_x", "dra_g"],
        ["dra_x", "dra_d", "dra_e"],
        ["dra_d", "dra_z", "dra_h", "dra_t", "dra_i", "dra_a", "dra_k", "dra_l"],
    ],
    "Cygnus": [["cyg_a", "cyg_g", "cyg_b"], ["cyg_d", "cyg_g", "cyg_e", "cyg_z"]],
    "Lyra": [["lyr_a", "lyr_e", "lyr_z", "lyr_a"], ["lyr_z", "lyr_d", "lyr_g", "lyr_b", "lyr_z"]],
    "Aquila": [["aql_g", "aql_a", "aql_b", "aql_t"], ["aql_a", "aql_d", "aql_l"], ["aql_d", "aql_z"]],
    "Delphinus": [["del_e", "del_b", "del_a", "del_g", "del_d", "del_b"]],
    "Hercules": [
        ["her_p", "her_h", "her_z", "her_e", "her_p"],
        ["her_z", "her_b"],
        ["her_e", "her_d", "her_a"],
    ],
    "Corona Borealis": [["crb_t", "crb_b", "crb_a", "crb_g", "crb_d", "crb_e"]],
    "Bootes": [["boo_a", "boo_e", "boo_d", "boo_b", "boo_g", "boo_r", "boo_a"], ["boo_a", "boo_h"]],
    "Ophiuchus": [["oph_a", "oph_k", "oph_d", "oph_e", "oph_z", "oph_h", "oph_b", "oph_a"]],
    "Andromeda": [["and_a", "and_d", "and_b", "and_g"], ["and_b", "and_m", "and_n"]],
    "Pegasus": [
        ["and_a", "peg_b", "peg_a", "peg_g", "and_a"],
        ["peg_a", "peg_z", "peg_t", "peg_e"],
        ["peg_b", "peg_h"],
    ],
    "Perseus": [
        ["per_h", "per_g", "per_a", "per_d", "per_e", "per_z"],
        ["per_a", "per_b", "per_r"],
    ],
    "Auriga": [["aur_a", "aur_b", "aur_t", "tau_b", "aur_i", "aur_a"]],
    "Taurus": [
        ["tau_b", "tau_e", "tau_d", "tau_g"],
        ["tau_z", "tau_a", "tau_t", "tau_g", "tau_l", "tau_o"],
    ],
    "Gemini": [
        ["gem_a", "gem_e", "gem_m", "gem_h"],
        ["gem_b", "gem_d", "gem_z", "gem_g"],
        ["gem_a", "gem_b"],
    ],
    "Canis Major": [
        ["cma_b", "cma_a", "cma_o", "cma_d", "cma_h"],
        ["cma_d", "cma_e", "cma_z"],
        ["cma_a", "cma_g"],
    ],
    "Canis Minor": [["cmi_a", "cmi_b"]],
    "Lepus": [["lep_m", "lep_a", "lep_b", "lep_e"], ["lep_a", "lep_d", "lep_g", "lep_b"]],
    "Cancer": [["cnc_b", "cnc_d", "cnc_g", "cnc_i"], ["cnc_d", "cnc_a"]],
    "Leo": [
        ["leo_a", "leo_h", "leo_g", "leo_z", "leo_m", "leo_e"],
        ["leo_g", "leo_d", "leo_b", "leo_t", "leo_a"],
        ["leo_d", "leo_t"],
    ],
    "Virgo": [
        ["vir_b", "vir_h", "vir_g", "vir_a"],
        ["vir_g", "vir_d", "vir_e"],
        ["vir_d", "vir_z", "vir_a"],
    ],
    "Libra": [["lib_s", "lib_a", "lib_b", "lib_g", "lib_a"]],
    "Scorpius": [
        ["sco_b", "sco_d", "sco_p"],
        ["sco_d", "sco_s", "sco_a", "sco_t", "sco_e", "sco_m", "sco_z", "sco_h", "sco_th", "sco_i", "sco_k", "sco_l"],
    ],
    "Sagittarius": [
        ["sgr_g", "sgr_e", "sgr_z", "sgr_ph", "sgr_d", "sgr_g"],
        ["sgr_d", "sgr_l", "sgr_ph"],
        ["sgr_ph", "sgr_s", "sgr_t", "sgr_z"],
    ],
    "Capricornus": [["cap_a", "cap_b", "cap_ps", "cap_o", "cap_z", "cap_d", "cap_g", "cap_b"]],
    "Aries": [["ari_41", "ari_a", "ari_b", "ari_g"]],
    "Triangulum": [["tri_a", "tri_b", "tri_g", "tri_a"]],
    "Corvus": [["crv_g", "crv_d", "crv_b", "crv_e", "crv_g"]],
    "Crux": [["cru_a", "cru_g"], ["cru_b", "cru_d"]],
    "Centaurus": [["cen_a", "cen_b"]],
}


def _parse(ra_hms: str, dec_dm: str) -> tuple[float, float]:
    h, m, s = (float(v) for v in ra_hms.split())
    sign = -1.0 if dec_dm.strip().startswith("-") else 1.0
    d, mm = (float(v) for v in dec_dm.replace("+", "").replace("-", "").split())
    return 15.0 * (h + m / 60 + s / 3600), sign * (d + mm / 60)


STARS: dict[str, tuple[float, float]] = {key: _parse(*value) for key, value in _STARS.items()}


def label_position(name: str) -> tuple[float, float]:
    """Mean position of a figure's stars (deg), for placing its name."""
    keys = {key for line in FIGURES[name] for key in line}
    ra = np.radians([STARS[k][0] for k in keys])
    dec = np.radians([STARS[k][1] for k in keys])
    x, y, z = (np.cos(dec) * np.cos(ra)).mean(), (np.cos(dec) * np.sin(ra)).mean(), np.sin(dec).mean()
    return float(np.degrees(np.arctan2(y, x)) % 360), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def segments():
    """Yield (name, ra1, dec1, ra2, dec2) for every line of every figure."""
    for name, lines in FIGURES.items():
        for line in lines:
            for a, b in zip(line[:-1], line[1:]):
                yield name, *STARS[a], *STARS[b]
