"""LIPDock + RMSD-Pred sınaması: kollar, komut, özet."""
import kite_lipdock_gnn as G


def test_arms_from():
    ok = dict(status="success", is_reranked=True)
    assert G.arms_from([1.0, 3.0, 4.0], ok) == (1.0, 3.0)            # GNN seçimi başa alındı; fiziksel ilk = ikinci
    assert G.arms_from([1.0, 3.0], dict(status="success", is_reranked=False)) == (1.0, 1.0)
    assert G.arms_from([1.0, 3.0], None) == (None, 1.0)              # rapor yok: G1 başarısız, G0 çıktı ilk pozu
    assert G.arms_from([1.0], dict(status="timeout")) == (None, 1.0)
    assert G.arms_from([], ok) == (None, None)


def test_command_flags(tune_ids, tmp_path):
    from kitedock import evalkit
    case = evalkit.load_case(tune_ids[0])
    cmd = G.command(case, 20260926, G.ROOT / "artifacts/x/p.pdbqt", G.ROOT / "artifacts/x/s.json",
                    G.ROOT / "artifacts/x/g.json", "exe")
    assert cmd[0] == "exe" and "--run_gnn_gpu" in cmd
    assert cmd[cmd.index("--gnn_out") + 1].endswith("g.json") and cmd[cmd.index("--seed") + 1] == "20260926"


def test_summarize():
    ids, seeds = ["a", "b"], [1]
    arms = dict(G1={("a", 1): 1.0, ("b", 1): None}, G0={("a", 1): 3.0, ("b", 1): 1.0},
                vina={("a", 1): 1.5, ("b", 1): 2.5})
    o = G.summarize(ids, seeds, arms, 100, 1)
    assert o["top1"] == dict(G1=0.5, G0=0.5, vina=0.5)
    assert o["paired"]["G1-vina"]["only_a"] == 0 and o["paired"]["G1-G0"]["only_a"] == 1
