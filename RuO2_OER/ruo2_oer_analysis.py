#!/usr/bin/env python3
"""
RuO2 OER 분석 | MACE + CHGNet | 자동 메커니즘 탐지
=====================================================
구조: RuO2 / W_sub / W_int / WSi_sub / WSi_int
메커니즘 자동 탐지:
  AEM  Adsorbate Evolution Mechanism   : * → OH* → O* → OOH* → O₂
  DCM  Direct Coupling Mechanism       : 2×(OH*→O*) → O₂  (OOH* 우회)
  LOM  Lattice Oxygen Mechanism        : Obr 격자산소 직접 참여
→ 세 메커니즘 중 과전압(η)이 가장 낮은 것을 활성 메커니즘으로 자동 선택
"""

import os, sys, warnings
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from copy import deepcopy

from mp_api.client import MPRester
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.core.surface import SlabGenerator
from ase import Atoms
from ase.constraints import FixAtoms
from ase.optimize import FIRE
from ase.io import write
from mace.calculators import mace_mp
from chgnet.model.model import CHGNet
from chgnet.model.dynamics import CHGNetCalculator

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
MP_API_KEY = "2EWXF0sztxV3v4FngKiZYNljuNdJ40Ks"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

T      = 298.15
U_EQ   = 1.23      # V
G_OER  = 4.92      # eV (4 × 1.23 V)

# ZPE + 엔트로피 보정 (Man et al. 2011)
ZPE = {"OH": 0.40, "O": 0.05, "OOH": 0.40}

# 기체상 열역학 보정 (298 K)
G_H2_CORR  = -0.31
G_H2O_CORR = -0.67

# LOM 화학 단계 kinetic penalty threshold (eV)
LOM_CHEM_THRESHOLD = 0.3

# ─────────────────────────────────────────────
# 엔진 로딩
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  ⚙️  MACE + CHGNet 이중 엔진 로딩 (Float64)")
print("="*60)
torch.set_default_dtype(torch.float64)

CALC_MACE = mace_mp(model="small", dispersion=False,
                    default_dtype="float64", device="cpu")
print("  ✅ MACE-MP  (Main optimizer)")

_chg = CHGNet.load().to("cpu").double()
CALC_CHG = CHGNetCalculator(model=_chg)
print("  ✅ CHGNet   (Energy verifier)")


# ─────────────────────────────────────────────
# 1. 구조 생성기
# ─────────────────────────────────────────────
class StructureBuilder:
    def __init__(self, api_key):
        self.api_key = api_key

    def fetch_ruo2(self):
        print("\n  📡 Materials Project → RuO₂ ...")
        with MPRester(self.api_key) as mpr:
            docs = mpr.materials.summary.search(
                formula="RuO2",
                fields=["structure", "material_id", "is_stable", "energy_above_hull"])
        docs.sort(key=lambda d: d.energy_above_hull)
        best = docs[0]
        print(f"  ✅ {best.material_id}  Ehull={best.energy_above_hull:.4f} eV/atom")
        return best.structure

    def build_110_slab(self, pmg, supercell=(2, 1, 1)):
        print("  🔨 RuO₂ (110) slab 생성...")
        gen = SlabGenerator(pmg, (1,1,0), min_slab_size=10.0,
                            min_vacuum_size=12.0, center_slab=True, primitive=True)
        slabs = gen.get_slabs(symmetrize=True)
        slab = (slabs or gen.get_slabs())[0]
        ase_slab = AseAtomsAdaptor.get_atoms(slab).repeat(supercell)
        print(f"  ✅ {len(ase_slab)} atoms | cell={[f'{v:.2f}' for v in ase_slab.cell.lengths()]}")
        return ase_slab

    @staticmethod
    def fix_bottom(slab, frac=0.40):
        zmin, zmax = slab.positions[:,2].min(), slab.positions[:,2].max()
        mask = [a.position[2] < zmin + (zmax-zmin)*frac for a in slab]
        slab.set_constraint(FixAtoms(mask=mask))
        return slab

    @staticmethod
    def top_ru(slab, n=5):
        ru = [(i, slab.positions[i,2]) for i,s in
              enumerate(slab.get_chemical_symbols()) if s=="Ru"]
        return [i for i,_ in sorted(ru, key=lambda x:-x[1])[:n]]

    def w_sub(self, slab, n=1):
        s = slab.copy(); sym = s.get_chemical_symbols()
        for i in self.top_ru(s, n+2)[1:1+n]: sym[i] = "W"
        s.set_chemical_symbols(sym)
        print(f"  🔵 W 치환: {n}개 Ru→W")
        return s

    def w_int(self, slab, n=1):
        s = slab.copy(); top = self.top_ru(s, 3)
        ref = s.positions[top[0]]
        for k in range(n):
            s.append("W"); s.positions[-1] = ref + [1.0+k*2, 1.0, -2.0]
        print(f"  🔵 W 삽입: {n}개 interstitial")
        return s

    def wsi_sub(self, slab, nw=1, ns=1):
        s = slab.copy(); sym = s.get_chemical_symbols()
        tops = self.top_ru(s, nw+ns+2)
        for i in tops[1:1+nw]: sym[i] = "W"
        for i in tops[1+nw:1+nw+ns]: sym[i] = "Si"
        s.set_chemical_symbols(sym)
        print(f"  🟢 W+Si 치환: {nw}W,{ns}Si")
        return s

    def wsi_int(self, slab, nw=1, ns=1):
        s = slab.copy(); top = self.top_ru(s, 3); ref = s.positions[top[0]]
        for k in range(nw):
            s.append("W"); s.positions[-1] = ref + [1.0+k*2.5,  1.0, -2.0]
        for k in range(ns):
            s.append("Si"); s.positions[-1] = ref + [-1.5+k*2.5, -1.0, -2.5]
        print(f"  🟢 W+Si 삽입: {nw}W,{ns}Si interstitial")
        return s


# ─────────────────────────────────────────────
# 2. 기저 계산기
# ─────────────────────────────────────────────
class OERCalc:
    FMAX  = 0.05
    STEPS = 120

    def __init__(self, calc_main, calc_verify):
        self.cm = calc_main
        self.cv = calc_verify

    def relax(self, atoms, label=""):
        """MACE 완화 + CHGNet 검증 → (E_mace, E_chg, atoms_relaxed)"""
        a = atoms.copy()
        a.calc = self.cm
        try:
            FIRE(a, logfile=None).run(fmax=self.FMAX, steps=self.STEPS)
            Em = a.get_potential_energy()
        except Exception as e:
            print(f"    ⚠️  MACE [{label}]: {e}")
            return None, None, a
        try:
            a.calc = self.cv; Ec = a.get_potential_energy()
        except:
            Ec = None
        diff = abs(Em-Ec) if Ec else float("nan")
        ok = "✅" if (np.isnan(diff) or diff < 0.5) else "⚠️"
        print(f"    {ok} {label:<20} MACE={Em:+.4f}  "
              f"CHG={Ec:+.4f if Ec else 'N/A':>9}  Δ={diff:.3f}")
        return Em, Ec, a

    def ref_molecules(self):
        print("\n  📐 참조 분자 에너지 (H₂, H₂O)...")
        h2  = Atoms("H2",  positions=[[0,0,0],[0,0,0.741]], cell=[10]*3, pbc=True)
        h2o = Atoms("H2O", positions=[[0,.757,-.587],[0,-.757,-.587],[0,0,0]],
                    cell=[12]*3, pbc=True)
        Eh2,  _, _ = self.relax(h2,  "H₂")
        Eh2o, _, _ = self.relax(h2o, "H₂O")
        Gh2  = Eh2  + G_H2_CORR  if Eh2  else None
        Gh2o = Eh2o + G_H2O_CORR if Eh2o else None
        if Gh2 and Gh2o:
            print(f"    G(H₂)={Gh2:.4f}  G(H₂O)={Gh2o:.4f} eV")
        return Gh2, Gh2o

    @staticmethod
    def place(slab, ads, site):
        """활성 사이트 위에 OH*/O*/OOH* 배치"""
        s = slab.copy(); p = s.positions[site].copy()
        if ads == "O":
            s.append("O"); s.positions[-1] = p + [0, 0, 1.85]
        elif ads == "OH":
            s.append("O"); s.positions[-1] = p + [0,    0, 2.00]
            s.append("H"); s.positions[-1] = p + [0.77, 0, 2.97]
        elif ads == "OOH":
            s.append("O"); s.positions[-1] = p + [0,    0,    2.00]
            s.append("O"); s.positions[-1] = p + [1.20, 0,    2.75]
            s.append("H"); s.positions[-1] = p + [1.95, 0.50, 2.75]
        return s

    def calc_intermediates(self, slab, G_h2, G_h2o):
        """
        Clean slab + OH*/O*/OOH* 완화 → 중간체 에너지 딕셔너리 반환
        {E_clean, E_OH, E_O, E_OOH, slab_r, active_ru, E_clean_chg}
        """
        # Clean slab
        E_cl, E_cl_c, slab_r = self.relax(slab.copy(), "Clean slab")
        if E_cl is None: return None

        ru = [(i, slab_r.positions[i,2])
              for i,s in enumerate(slab_r.get_chemical_symbols()) if s=="Ru"]
        if not ru: return None
        active = max(ru, key=lambda x: x[1])[0]

        energies = {"E_clean": E_cl, "E_clean_chg": E_cl_c,
                    "slab_r": slab_r, "active_ru": active}

        for ads in ("OH", "O", "OOH"):
            s_ads = self.place(slab_r, ads, active)
            s_ads.set_constraint(slab_r.constraints)
            Em, Ec, _ = self.relax(s_ads, f"*{ads}")
            if Em is None: return None
            energies[f"E_{ads}"]     = Em
            energies[f"E_{ads}_chg"] = Ec

        return energies


# ─────────────────────────────────────────────
# 3. 메커니즘 탐지기
# ─────────────────────────────────────────────
class MechanismDetector:
    """
    AEM / DCM / LOM 세 메커니즘을 모두 시도하여
    과전압(η)이 가장 낮은 메커니즘을 자동 선택
    ─────────────────────────────────────────────
    AEM  * → OH* → O* → OOH* → O₂
         4개 전기화학 단계
    DCM  2×(H₂O→OH*→O*) → O₂  (직접 O-O 결합, OOH* 없음)
         4개 전기화학 + 1개 화학 단계
    LOM  격자 산소(Obr) 직접 참여
         O_lat + OH* → OOH*_vac (화학) + 3개 전기화학 단계
    ─────────────────────────────────────────────
    """

    def __init__(self, oer_calc: OERCalc):
        self.oer = oer_calc

    # ── 공통 유틸 ──────────────────────────────
    @staticmethod
    def _top_ru(slab, n=2):
        ru = [(i, slab.positions[i,2])
              for i,s in enumerate(slab.get_chemical_symbols()) if s=="Ru"]
        return [i for i,_ in sorted(ru, key=lambda x:-x[1])[:n]]

    @staticmethod
    def _find_obr(slab, top_ru_z, z_tol=3.0, bond_cut=2.3):
        """표면 bridging O (Obr): Ru 이웃 ≥2 개인 O 원자"""
        syms = slab.get_chemical_symbols()
        ru_pos = slab.positions[[i for i,s in enumerate(syms) if s=="Ru"]]
        obr = []
        for i, (s, p) in enumerate(zip(syms, slab.positions)):
            if s != "O": continue
            if p[2] < top_ru_z - z_tol: continue
            n_ru = (np.linalg.norm(ru_pos - p, axis=1) < bond_cut).sum()
            if n_ru >= 2:
                obr.append((i, p[2]))
        # z 내림차순
        return [i for i,_ in sorted(obr, key=lambda x:-x[1])]

    @staticmethod
    def _rebuild_fix(slab, frac=0.40):
        zmin, zmax = slab.positions[:,2].min(), slab.positions[:,2].max()
        mask = [a.position[2] < zmin + (zmax-zmin)*frac for a in slab]
        slab.set_constraint(FixAtoms(mask=mask))
        return slab

    # ── AEM ────────────────────────────────────
    def _aem(self, imed, G_h2, G_h2o):
        """AEM: * → OH* → O* → OOH* → O₂"""
        mu_H = 0.5 * G_h2
        Gcl = imed["E_clean"]
        Goh  = imed["E_OH"]  + ZPE["OH"]
        Go   = imed["E_O"]   + ZPE["O"]
        Gooh = imed["E_OOH"] + ZPE["OOH"]

        dG1 = (Goh - Gcl) - G_h2o + mu_H
        dG2 = (Go  - Goh)          + mu_H
        dG3 = (Gooh - Go) - G_h2o  + mu_H
        dG4 = G_OER - (dG1+dG2+dG3)

        dGs = [dG1, dG2, dG3, dG4]
        eta = max(dGs) - U_EQ

        # CHGNet cross-check
        if all(imed.get(f"E_{k}_chg") for k in ("OH","O","OOH")) \
                and imed.get("E_clean_chg"):
            gc = imed["E_clean_chg"]
            goh_c  = imed["E_OH_chg"]  + ZPE["OH"]
            go_c   = imed["E_O_chg"]   + ZPE["O"]
            gooh_c = imed["E_OOH_chg"] + ZPE["OOH"]
            d1c = (goh_c-gc) - G_h2o + mu_H
            d2c = (go_c-goh_c) + mu_H
            d3c = (gooh_c-go_c) - G_h2o + mu_H
            d4c = G_OER-(d1c+d2c+d3c)
            eta_c = max([d1c,d2c,d3c,d4c]) - U_EQ
        else:
            eta_c = float("nan")

        return {
            "mechanism": "AEM",
            "steps": ["H₂O→OH*", "OH*→O*", "O*+H₂O→OOH*", "OOH*→O₂"],
            "dGs": dGs, "eta": eta, "eta_chg": eta_c,
            "lim_step": int(np.argmax(dGs))+1,
            "dG1":dG1,"dG2":dG2,"dG3":dG3,"dG4":dG4,
            "DGOH": dG1, "DGO": dG1+dG2,
            "note": f"Limiting step {int(np.argmax(dGs))+1}",
        }

    # ── DCM ────────────────────────────────────
    def _dcm(self, imed, G_h2, G_h2o):
        """
        DCM: 2×(H₂O→OH*→O*) → O₂ 직접 결합 (OOH* 없음)

        CHE 분석:
          2×ΔG₁ + 2×ΔG₂ + ΔG_coupling = 4.92 eV
          ΔG_coupling = 4.92 − 2(ΔG₁+ΔG₂)

        η_DCM = max(ΔG₁, ΔG₂) − 1.23  [전기화학 단계만]
        ΔG_coupling < 0 → O-O 결합 자발적 (DCM 유리)
        ΔG_coupling > 0 → 화학적 장벽 존재
        """
        slab_r = imed["slab_r"]
        active = imed["active_ru"]
        E_cl   = imed["E_clean"]
        mu_H   = 0.5 * G_h2

        Gcl  = E_cl
        Goh  = imed["E_OH"]  + ZPE["OH"]
        Go   = imed["E_O"]   + ZPE["O"]

        dG1 = (Goh - Gcl) - G_h2o + mu_H
        dG2 = (Go  - Goh)          + mu_H

        # 열역학적 O-O 결합 에너지 (보존 조건)
        dG_couple = G_OER - 2*(dG1 + dG2)

        # 물리적 2O* 인접 상호작용 계산
        top_sites = self._top_ru(slab_r, 4)
        dG_2O_adj = None
        if len(top_sites) >= 2:
            s2 = slab_r.copy()
            for site in top_sites[:2]:
                s2.append("O")
                s2.positions[-1] = s2.positions[site] + [0, 0, 1.85]
            s2 = self._rebuild_fix(s2)
            E2O, _, _ = self.oer.relax(s2, "2O* adjacent")
            if E2O is not None:
                E1O = imed["E_O"]
                # 2O* 상호작용 에너지 (vs 2× 독립 O*)
                dG_2O_adj = (E2O + 2*ZPE["O"]) - (E_cl + 2*(E1O - E_cl + ZPE["O"]))

        # DCM 과전압
        if dG_couple <= 0:
            eta = max(dG1, dG2) - U_EQ
            note = f"O-O 결합 자발 (ΔG_c={dG_couple:+.3f} eV) → DCM 활성"
        else:
            eta = max(dG1, dG2, dG_couple/2) - U_EQ
            note = f"화학적 O-O 장벽 (ΔG_c={dG_couple:+.3f} eV)"

        dGs = [dG1, dG2, dG_couple/2, dG_couple/2]

        return {
            "mechanism": "DCM",
            "steps": ["H₂O→OH*", "OH*→O*", "O*‖O*→O₂(½)", "O*‖O*→O₂(½)"],
            "dGs": dGs, "eta": eta, "eta_chg": float("nan"),
            "lim_step": int(np.argmax(dGs))+1,
            "dG1": dG1, "dG2": dG2, "dG3": dG_couple/2, "dG4": dG_couple/2,
            "dG_coupling": dG_couple,
            "dG_2O_adj": dG_2O_adj,
            "DGOH": dG1, "DGO": dG1+dG2,
            "note": note,
        }

    # ── LOM ────────────────────────────────────
    def _lom(self, imed, G_h2, G_h2o):
        """
        LOM: 격자 산소(Obr) 직접 참여

        메커니즘:
          (1) H₂O + * → OH* + H⁺+e⁻                     [전기화학, ΔG₁]
          (2) OH* + O_lat → OOH*_vac                      [화학,    ΔG₂_chem]
          (3) OOH*_vac → O₂ + *_vac + H⁺+e⁻             [전기화학, ΔG₃]
          (4) V_O + H₂O → O_lat + 2H⁺+2e⁻               [전기화학, ΔG₄]

        from conservation: ΔG₁+ΔG₂_chem+ΔG₃+ΔG₄ = 4.92 eV
        ΔG₄ = G(clean) - G(vac) - G_h2o + G_h2  = -ΔG_vac
        ΔG₃ = 4.92 - ΔG₁ - ΔG₂_chem - ΔG₄
        η_LOM = max(ΔG₁, ΔG₃, ΔG₄/2, ΔG₄/2) − 1.23  [전기화학만]
        """
        slab_r = imed["slab_r"]
        active = imed["active_ru"]
        E_cl   = imed["E_clean"]
        E_OH   = imed["E_OH"]
        mu_H   = 0.5 * G_h2
        mu_O   = G_h2o - G_h2    # O 화학 포텐셜

        # (a) Obr 탐지
        top_z = slab_r.positions[active, 2]
        obr_list = self._find_obr(slab_r, top_z)
        if not obr_list:
            return {"mechanism": "LOM", "eta": float("inf"),
                    "note": "Obr 없음 → LOM 불가", "feasible": False}

        # (b) 공공(vacancy) 슬랩 생성
        obr_idx  = obr_list[0]          # 가장 높은 Obr
        obr_pos  = slab_r.positions[obr_idx].copy()
        vac_slab = slab_r.copy()
        del vac_slab[obr_idx]
        vac_slab = self._rebuild_fix(vac_slab)

        E_vac, _, vac_r = self.oer.relax(vac_slab, "Vac slab")
        if E_vac is None:
            return {"mechanism": "LOM", "eta": float("inf"),
                    "note": "공공 완화 실패", "feasible": False}

        # 공공 형성 에너지
        dG_vac = E_vac - E_cl + mu_O

        # (c) 공공 슬랩 위 OOH* (격자 O 제거 후 활성 Ru에 OOH*)
        ru_vac = [(i, vac_r.positions[i,2])
                  for i,s in enumerate(vac_r.get_chemical_symbols()) if s=="Ru"]
        active_vac = max(ru_vac, key=lambda x: x[1])[0]

        s_ooh_vac = OERCalc.place(vac_r, "OOH", active_vac)
        s_ooh_vac = self._rebuild_fix(s_ooh_vac)
        E_OOH_vac, _, _ = self.oer.relax(s_ooh_vac, "OOH* on Vac")

        # (d) 공공 부분 재충전 (OH 삽입 위치)
        s_oh_vac = vac_r.copy()
        s_oh_vac.append("O"); s_oh_vac.positions[-1] = obr_pos
        s_oh_vac.append("H"); s_oh_vac.positions[-1] = obr_pos + [0, 0, 0.97]
        s_oh_vac = self._rebuild_fix(s_oh_vac)
        E_OH_vac, _, _ = self.oer.relax(s_oh_vac, "OH in V_O")

        if E_OOH_vac is None or E_OH_vac is None:
            return {"mechanism": "LOM", "eta": float("inf"),
                    "note": "LOM 중간체 실패", "feasible": False}

        # (e) CHE 계산
        G_OH_cl  = E_OH      + ZPE["OH"]
        G_OOH_v  = E_OOH_vac + ZPE["OOH"]

        # ΔG₁: H₂O→OH*
        dG1 = (G_OH_cl - E_cl) - G_h2o + mu_H

        # ΔG₂ (화학): OH* + O_lat → OOH*_vac  (전자 이동 없음)
        dG2_chem = G_OOH_v - G_OH_cl

        # ΔG₄: V_O + H₂O → O_lat + 2H⁺+2e⁻  (= -ΔG_vac, 2전자)
        dG4_total = -dG_vac           # 2전자 합계
        dG4a = dG4b = dG4_total / 2  # 균등 분할

        # ΔG₃ (보존 조건)
        dG3 = G_OER - dG1 - dG2_chem - dG4_total

        # LOM 과전압 (전기화학 단계만)
        dGs_elec = [dG1, dG3, dG4a, dG4b]
        eta = max(dGs_elec) - U_EQ

        # 화학 단계 장벽 보정
        if dG2_chem > LOM_CHEM_THRESHOLD:
            eta += (dG2_chem - LOM_CHEM_THRESHOLD)
            note = (f"O-O 격자 결합 장벽 ΔG₂_chem={dG2_chem:+.3f} eV"
                    f" → 보정 η={eta:.3f} V")
        else:
            note = f"격자 O 결합 자발 ΔG₂_chem={dG2_chem:+.3f} eV"

        dGs_all = [dG1, dG2_chem, dG3, (dG4a+dG4b)/2]

        return {
            "mechanism": "LOM",
            "steps": ["H₂O→OH*", "OH*+O_lat→OOH*(화학)", "OOH*→O₂", "V_O 재충전"],
            "dGs": dGs_all, "eta": eta, "eta_chg": float("nan"),
            "lim_step": int(np.argmax([dG1, max(dG2_chem,0), dG3, (dG4a+dG4b)/2]))+1,
            "dG1": dG1, "dG2": dG2_chem, "dG3": dG3, "dG4": dG4_total,
            "dG_vac": dG_vac, "dG2_chem": dG2_chem,
            "DGOH": dG1, "DGO": dG1+dG2_chem,
            "note": note, "feasible": True,
        }

    # ── 자동 탐지 메인 ──────────────────────────
    def detect(self, slab, label, G_h2, G_h2o):
        """
        전체 메커니즘 시도 → η 최소 메커니즘 자동 선택
        반환: best_result dict (label, mechanism, dGs, eta, ... 포함)
        """
        print(f"\n{'═'*60}")
        print(f"  🔬 [{label}] — 메커니즘 자동 탐지")
        print(f"{'═'*60}")

        # ── 공통 중간체 계산 ──────────────────
        imed = self.oer.calc_intermediates(
            self.oer.oer_calc_fix_bottom(slab), G_h2, G_h2o)
        if imed is None:
            print("  ❌ 공통 중간체 계산 실패")
            return None

        print(f"\n  📐 메커니즘별 과전압 계산 중...")

        # ── AEM ───────────────────────────────
        print("\n  [1/3] AEM")
        res_aem = self._aem(imed, G_h2, G_h2o)

        # ── DCM ───────────────────────────────
        print("\n  [2/3] DCM (2O* 직접 결합)")
        res_dcm = self._dcm(imed, G_h2, G_h2o)

        # ── LOM ───────────────────────────────
        print("\n  [3/3] LOM (격자 산소)")
        res_lom = self._lom(imed, G_h2, G_h2o)

        # ── 비교 및 선택 ──────────────────────
        candidates = [r for r in [res_aem, res_dcm, res_lom]
                      if r and np.isfinite(r["eta"])]
        if not candidates:
            print("  ❌ 모든 메커니즘 실패")
            return None

        best = min(candidates, key=lambda x: x["eta"])

        # ── 결과 출력 ─────────────────────────
        print(f"\n  {'─'*58}")
        print(f"  {'메커니즘':<8} {'η (V)':>8}  {'ΔG₁':>7} {'ΔG₂':>7} "
              f"{'ΔG₃':>7} {'ΔG₄':>7}  비고")
        print(f"  {'─'*58}")
        for r in [res_aem, res_dcm, res_lom]:
            if r is None: continue
            is_best = "★" if r is best else " "
            eta_str = f"{r['eta']:.3f}" if np.isfinite(r['eta']) else " inf "
            print(f"  {is_best}{r['mechanism']:<7} {eta_str:>8}  "
                  f"{r['dG1']:>7.3f} {r['dG2']:>7.3f} "
                  f"{r['dG3']:>7.3f} {r['dG4']:>7.3f}")
        print(f"  {'─'*58}")
        print(f"  ⚡ 선택된 메커니즘: {best['mechanism']}  "
              f"η = {best['eta']:.3f} V  (step {best['lim_step']} limiting)")
        print(f"     {best['note']}")
        print(f"  {'─'*58}")

        best["label"]           = label
        best["all_mechanisms"]  = {r["mechanism"]: r for r in [res_aem, res_dcm, res_lom] if r}
        best["eta_chg"]         = res_aem.get("eta_chg", float("nan"))
        return best


# OERCalc에 헬퍼 메서드 추가 (MechanismDetector에서 필요)
def _oer_fix_bottom(self, slab, frac=0.40):
    zmin, zmax = slab.positions[:,2].min(), slab.positions[:,2].max()
    mask = [a.position[2] < zmin+(zmax-zmin)*frac for a in slab]
    slab.set_constraint(FixAtoms(mask=mask))
    return slab

OERCalc.oer_calc_fix_bottom = _oer_fix_bottom


# ─────────────────────────────────────────────
# 4. 시각화
# ─────────────────────────────────────────────
MECH_COLOR = {"AEM": "#2196F3", "DCM": "#FF9800", "LOM": "#4CAF50"}
STRUCT_PALETTE = {
    "RuO2 (clean)": "#1565C0",
    "W_sub":        "#E65100",
    "W_int":        "#BF360C",
    "WSi_sub":      "#1B5E20",
    "WSi_int":      "#004D40",
}

def _sc(label):
    for k,v in STRUCT_PALETTE.items():
        if k in label: return v
    return "#546E7A"


def plot_free_energy(results, save):
    fig, ax = plt.subplots(figsize=(13, 7))
    for r in sorted(results, key=lambda x: x["eta"]):
        dGs = [r["dG1"], r["dG2"], r["dG3"], r["dG4"]]
        cum  = [0.0] + list(np.cumsum(dGs))
        c    = _sc(r["label"])
        mech = r["mechanism"]
        ls   = "--" if mech == "DCM" else ("-." if mech == "LOM" else "-")
        ax.plot(range(5), cum, "o"+ls, color=c, lw=2.4, ms=8,
                label=f"{r['label']} [{mech}]  η={r['eta']:.3f}V")
        ls_idx = r["lim_step"]-1
        ax.annotate("", xy=(ls_idx+1, cum[ls_idx+1]), xytext=(ls_idx, cum[ls_idx]),
                    arrowprops=dict(arrowstyle="->", color=c, lw=2.0, ls="dashed"))

    ax.axhline(0,     color="gray", lw=0.8, ls="--", alpha=0.4)
    ax.axhline(G_OER, color="gray", lw=0.8, ls="--", alpha=0.4)
    ax.text(4.05, G_OER+0.05, "4.92 eV", fontsize=9, color="gray")

    ax.set_xticks(range(5))
    ax.set_xticklabels(["*\n(bare)", "Int.1", "Int.2", "Int.3", "O₂+*"], fontsize=11)
    ax.set_ylabel("Cumulative ΔG (eV)", fontsize=13)
    ax.set_title("OER Free Energy Diagram  (U=0 V, T=298 K)\n"
                 "Line style: solid=AEM  dashed=DCM  dash-dot=LOM",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  💾 {save}")


def plot_overpotential_bar(results, save):
    fig, ax = plt.subplots(figsize=(11, 6))
    srt = sorted(results, key=lambda x: x["eta"])
    labels   = [f"{r['label']}\n[{r['mechanism']}]" for r in srt]
    etas_m   = [r["eta"]     for r in srt]
    etas_c   = [r["eta_chg"] for r in srt]
    colors   = [MECH_COLOR.get(r["mechanism"], "#9E9E9E") for r in srt]

    x = np.arange(len(labels)); w = 0.35
    b1 = ax.bar(x-w/2, etas_m, w, color=colors, edgecolor="k", lw=0.8,
                label="MACE", alpha=0.9)
    b2 = ax.bar(x+w/2, etas_c, w, color=colors, edgecolor="k", lw=0.8,
                label="CHGNet (AEM ref)", alpha=0.5, hatch="//")

    for bar, v in list(zip(b1, etas_m)) + list(zip(b2, etas_c)):
        if np.isfinite(v):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.axhline(0.37, color="red",   ls="--", lw=1.5, label="Theoretical min 0.37 V")
    ax.axhline(U_EQ, color="green", ls=":",  lw=1.5, label="U_eq 1.23 V")

    # 메커니즘 범례 패치
    for mech, col in MECH_COLOR.items():
        ax.add_patch(mpatches.Patch(color=col, label=f"{mech} mechanism"))

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Overpotential η (V)", fontsize=13)
    ax.set_title("OER Overpotential — 자동 메커니즘 선택 결과", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, ncol=2); ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, max(etas_m)*1.3+0.1)
    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  💾 {save}")


def plot_mechanism_pie(results, save):
    """메커니즘 분포 파이 차트"""
    from collections import Counter
    counts = Counter(r["mechanism"] for r in results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # (A) 파이 차트
    ax = axes[0]
    labels_p = list(counts.keys())
    sizes_p  = list(counts.values())
    colors_p = [MECH_COLOR.get(m,"#9E9E9E") for m in labels_p]
    ax.pie(sizes_p, labels=labels_p, colors=colors_p,
           autopct="%1.0f%%", startangle=90,
           textprops={"fontsize": 13, "fontweight": "bold"})
    ax.set_title("Active Mechanism Distribution", fontsize=13, fontweight="bold")

    # (B) η 비교: 모든 구조 × 3 메커니즘
    ax2 = axes[1]
    x_pos = np.arange(len(results))
    w = 0.28
    for j, mech in enumerate(["AEM","DCM","LOM"]):
        etas_m = [r["all_mechanisms"].get(mech, {}).get("eta", float("nan"))
                  for r in results]
        bars = ax2.bar(x_pos + (j-1)*w, etas_m, w,
                       color=MECH_COLOR[mech], alpha=0.8,
                       edgecolor="k", lw=0.6, label=mech)
        # 별표 표시: 선택된 메커니즘
        for i, (r, val) in enumerate(zip(results, etas_m)):
            if r["mechanism"] == mech and np.isfinite(val):
                ax2.text(x_pos[i]+(j-1)*w, val+0.01, "★",
                         ha="center", va="bottom", fontsize=11, color="black")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([r["label"] for r in results], rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("Overpotential η (V)", fontsize=12)
    ax2.set_title("η by Mechanism (★=selected)", fontsize=13, fontweight="bold")
    ax2.axhline(0.37, color="red", ls="--", lw=1.2, label="min 0.37V")
    ax2.legend(fontsize=10); ax2.grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  💾 {save}")


def plot_volcano(results, save):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # (A) Scaling
    ax = axes[0]
    for r in results:
        c = MECH_COLOR.get(r["mechanism"], "#9E9E9E")
        ax.scatter(r["DGOH"], r["DGO"], s=160, color=c, zorder=5,
                   edgecolors="k", lw=1.2)
        ax.annotate(f"{r['label'].split()[0]}\n[{r['mechanism']}]",
                    (r["DGOH"], r["DGO"]),
                    textcoords="offset points", xytext=(5,3), fontsize=7.5)
    x = np.linspace(min(r["DGOH"] for r in results)-0.3,
                    max(r["DGOH"] for r in results)+0.3, 100)
    ax.plot(x, 2*x, "--", color="gray", alpha=0.6, label="Universal: ΔGO*=2ΔGOH*")
    ax.set_xlabel("ΔGOH* (eV)", fontsize=12); ax.set_ylabel("ΔGO* (eV)", fontsize=12)
    ax.set_title("OER Scaling Relation", fontsize=13, fontweight="bold")
    for mech,col in MECH_COLOR.items():
        ax.scatter([],[], s=80, color=col, label=mech)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.2)

    # (B) Volcano
    ax2 = axes[1]
    for r in results:
        c = MECH_COLOR.get(r["mechanism"], "#9E9E9E")
        ax2.scatter(r["DGOH"], r["eta"], s=160, color=c, zorder=5,
                    edgecolors="k", lw=1.2)
        ax2.annotate(f"{r['label'].split()[0]}", (r["DGOH"], r["eta"]),
                     textcoords="offset points", xytext=(5,3), fontsize=8)
    ax2.axhline(0.37, color="red", ls="--", lw=1.2, label="min 0.37V")
    ax2.set_xlabel("ΔGOH* (eV)", fontsize=12)
    ax2.set_ylabel("Overpotential η (V)", fontsize=12)
    ax2.set_title("OER Activity Volcano", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  💾 {save}")


def plot_heatmap(results, save):
    labels = [f"{r['label']}\n[{r['mechanism']}]" for r in results]
    data   = np.array([[r["dG1"],r["dG2"],r["dG3"],r["dG4"]] for r in results])
    fig, ax = plt.subplots(figsize=(10, max(4, len(results)*1.0+1.5)))
    im = ax.imshow(data, cmap="RdYlGn_r", aspect="auto")
    plt.colorbar(im, ax=ax, label="ΔG (eV)")
    ax.set_xticks([0,1,2,3])
    ax.set_xticklabels(["Step 1", "Step 2", "Step 3", "Step 4"], fontsize=11)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=10)
    for i in range(len(labels)):
        for j in range(4):
            bold = (j == results[i]["lim_step"]-1)
            ax.text(j, i, f"{data[i,j]:+.3f}", ha="center", va="center",
                    fontsize=10, color="k", fontweight="bold" if bold else "normal")
    ax.set_title("ΔG Heatmap  (bold=rate-limiting step)  [★=selected mechanism]",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  💾 {save}")


# ─────────────────────────────────────────────
# 5. 메인
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  🧪 RuO₂ OER 자동 메커니즘 탐지 분석")
    print("  AEM | DCM | LOM  →  η 최소 메커니즘 자동 선택")
    print("="*60)

    builder  = StructureBuilder(MP_API_KEY)
    oer_calc = OERCalc(CALC_MACE, CALC_CHG)
    detector = MechanismDetector(oer_calc)

    # 기저 구조
    pmg       = builder.fetch_ruo2()
    base_slab = builder.fix_bottom(builder.build_110_slab(pmg))

    # 참조 에너지
    G_h2, G_h2o = oer_calc.ref_molecules()
    if G_h2 is None or G_h2o is None:
        sys.exit("❌ 참조 에너지 실패")

    # 구조 정의
    structures = [
        ("RuO2 (clean)", base_slab.copy()),
        ("W_sub",        builder.w_sub(base_slab.copy())),
        ("W_int",        builder.w_int(base_slab.copy())),
        ("WSi_sub",      builder.wsi_sub(base_slab.copy())),
        ("WSi_int",      builder.wsi_int(base_slab.copy())),
    ]

    # CIF 저장
    cif_dir = os.path.join(OUTPUT_DIR, "structures")
    os.makedirs(cif_dir, exist_ok=True)
    for name, slab in structures:
        write(os.path.join(cif_dir,
              name.replace(" ","_").replace("(","").replace(")","") + ".cif"), slab)
    print(f"\n  💾 구조 파일: {cif_dir}/")

    # ── 계산 루프 ──────────────────────────────
    all_results = []
    for label, slab in structures:
        result = detector.detect(builder.fix_bottom(slab), label, G_h2, G_h2o)
        if result:
            all_results.append(result)

    if not all_results:
        sys.exit("❌ 성공한 계산 없음")

    # ── 요약 출력 ──────────────────────────────
    print("\n\n" + "="*70)
    print("  📊 최종 OER 분석 결과 (자동 메커니즘 선택)")
    print("="*70)
    hdr = (f"  {'구조':<18} {'메커니즘':<6} {'η(V)':>7} {'η_CHG':>7}"
           f"  ΔG₁   ΔG₂   ΔG₃   ΔG₄  비고")
    print(hdr); print("  " + "─"*68)
    for r in sorted(all_results, key=lambda x: x["eta"]):
        ec = f"{r['eta_chg']:+.3f}" if np.isfinite(r.get("eta_chg",float("nan"))) else "  N/A "
        print(f"  {r['label']:<18} {r['mechanism']:<6} {r['eta']:>7.3f} {ec:>7}"
              f"  {r['dG1']:+.3f} {r['dG2']:+.3f} {r['dG3']:+.3f} {r['dG4']:+.3f}"
              f"  {r['note'][:35]}")
    print("="*70)

    # ── CSV 저장 ───────────────────────────────
    df = pd.DataFrame([{k: v for k, v in r.items()
                        if k not in ("dGs","steps","slab_r","all_mechanisms")}
                       for r in all_results])
    csv = os.path.join(OUTPUT_DIR, "OER_results.csv")
    df.to_csv(csv, index=False, float_format="%.4f")
    print(f"\n  💾 CSV: {csv}")

    # ── 플롯 ───────────────────────────────────
    print("\n  📈 그래프 생성...")
    plot_free_energy(all_results,    os.path.join(OUTPUT_DIR, "01_free_energy.png"))
    plot_overpotential_bar(all_results, os.path.join(OUTPUT_DIR, "02_overpotential.png"))
    plot_mechanism_pie(all_results,  os.path.join(OUTPUT_DIR, "03_mechanism_dist.png"))
    plot_volcano(all_results,        os.path.join(OUTPUT_DIR, "04_volcano.png"))
    plot_heatmap(all_results,        os.path.join(OUTPUT_DIR, "05_heatmap.png"))

    print(f"\n  ✅ 완료!  결과 폴더: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
