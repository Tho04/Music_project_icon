"""Test unitari di ontologia e regole. Eseguire con: python -m unittest test_regole -v"""
import unittest

from ontologia import GENERI_TARGET, costruisci_ontologia
import numpy as np
import pandas as pd

from regole import SOGLIE_BASE, classifica, predici


def _brano(**kw):
    base = dict(tempo_bpm=100.0, energia=0.5, valenza=0.5, danzabilita=0.5,
                acusticita=0.5, strumentalita=0.5, parlato=0.02)
    base.update(kw)
    return base


class TestOntologia(unittest.TestCase):
    def setUp(self):
        self.onto = costruisci_ontologia()

    def test_gerarchia_generi(self):
        self.assertTrue(issubclass(self.onto.House, self.onto.Elettronica))
        self.assertTrue(issubclass(self.onto.Ambient, self.onto.Elettronica))
        self.assertFalse(issubclass(self.onto.Rock, self.onto.Elettronica))

    def test_generi_target_presenti(self):
        for g in GENERI_TARGET:
            self.assertTrue(hasattr(self.onto, g), g)


class TestRegole(unittest.TestCase):
    def setUp(self):
        self.onto = costruisci_ontologia()

    def test_house_da_danza_ed_energia(self):
        b = _brano(danzabilita=0.8, energia=0.7, acusticita=0.1, tempo_bpm=125,
                   strumentalita=0.3)
        g, trace = classifica(b, self.onto)
        self.assertEqual(g, "House")
        self.assertIn("R1", [r.nome for r in trace])

    def test_ambient_da_bassa_energia_e_strumentalita(self):
        b = _brano(energia=0.2, strumentalita=0.8, danzabilita=0.2, acusticita=0.3)
        g, _ = classifica(b, self.onto)
        self.assertEqual(g, "Ambient")

    def test_classica_batte_jazz(self):
        b = _brano(acusticita=0.9, strumentalita=0.8, parlato=0.02, energia=0.5,
                   danzabilita=0.2, valenza=0.3, tempo_bpm=90)
        g, trace = classifica(b, self.onto)
        self.assertEqual(g, "Classica")
        self.assertIn("R3", [r.nome for r in trace])

    def test_hiphop_da_parlato(self):
        b = _brano(parlato=0.5, danzabilita=0.8, strumentalita=0.02)
        g, _ = classifica(b, self.onto)
        self.assertEqual(g, "HipHop")

    def test_bersaglio_astratto_si_distribuisce_ai_sottogeneri(self):
        # Solo R8 (Elettronica) scatta: il peso va diviso tra House e Ambient.
        # Per costruzione R1 non scatta (acusticita e tempo fuori soglia).
        b = _brano(danzabilita=0.65, energia=0.55, acusticita=0.1, tempo_bpm=100,
                   strumentalita=0.3, valenza=0.3)
        g, trace = classifica(b, self.onto)
        self.assertIn(g, ["House", "Ambient"])
        self.assertEqual([r.nome for r in trace], ["R8"])

    def test_il_genere_dalla_kb_decide_tra_house_e_ambient(self):
        # R1 (House) e R8 (Elettronica, quindi House e Ambient) scattano: House vince.
        b = _brano(danzabilita=0.8, energia=0.7, acusticita=0.1, tempo_bpm=125,
                   strumentalita=0.3)
        g, _ = classifica(b, self.onto)
        self.assertEqual(g, "House")

    def test_default_se_nessuna_regola(self):
        # Valori scelti per non attivare nessuna regola.
        b = _brano(energia=0.5, valenza=0.3, danzabilita=0.3, acusticita=0.1,
                   strumentalita=0.1, parlato=0.02)
        g, trace = classifica(b, self.onto)
        self.assertEqual(g, "Pop")
        self.assertEqual(trace, [])


class TestCoerenza(unittest.TestCase):
    def test_vettoriale_e_singolo_brano_coincidono(self):
        onto = costruisci_ontologia()
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "tempo_bpm": rng.uniform(60, 180, 300),
            "energia": rng.uniform(0, 1, 300), "valenza": rng.uniform(0, 1, 300),
            "danzabilita": rng.uniform(0, 1, 300), "acusticita": rng.uniform(0, 1, 300),
            "strumentalita": rng.uniform(0, 1, 300), "parlato": rng.uniform(0, 0.8, 300),
        })
        vett = predici(df, SOGLIE_BASE, onto)
        for i, row in enumerate(df.to_dict("records")):
            self.assertEqual(classifica(row, onto)[0], vett[i])


if __name__ == "__main__":
    unittest.main()
