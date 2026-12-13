# Rozpoznávanie kategórií oblečenia z obrázkov

Projekt v knižnici PyTorch zameraný na klasifikáciu 10 kategórií oblečenia z čiernobielych obrázkov (28×28 px) pomocou dátovej množiny **Fashion-MNIST**. Porovnáva tri architektúry neurónových sietí (`MLP`, `CNN` a `CNN_Dropout`) natrénované za rovnakých reprodukovateľných podmienok.

## Zdroj dát

- **Dataset:** Fashion-MNIST (60 000 trénovacích a 10 000 testovacích obrázkov v 10 vyvážených triedach)
- **Autori:** H. Xiao, K. Rasul, R. Vollgraf (Zalando Research, 2017)
- **Odkaz:** https://github.com/zalandoresearch/fashion-mnist (arXiv:1708.07747)

Dáta sa sťahujú automaticky pri prvom spustení do priečinka `data/` prostredníctvom `torchvision.datasets.FashionMNIST`.

## Štruktúra repozitára

```text
.
├── src/
│   ├── dataset.py          # nacitanie Fashion-MNIST, rozdelenie 50k/10k/10k, DataLoadery
│   ├── models.py           # definicie modelov MLP, CNN a CNN_Dropout (nn.Module)
│   ├── train.py            # trenovacia a validacna slucka, ukladanie najlepsich vah a kriviek
│   └── evaluate.py         # vyhodnotenie na testovacej mnozine, matice zamen a analyza chyb
├── checkpoints/            # ulozene najlepsie vahy modelov (*_best.pth)
├── results/
│   ├── metrics/            # historia trenovania (*_history.csv) a finalne vysledky (test_results.csv)
│   └── plots/              # krivky ucenia, matice zamen a ukazky chyb (*.png)
├── praca.pdf               # zaverecna sprava k projektu
└── README.md
```

## Požiadavky a inštalácia

Projekt vyžaduje Python 3 a nasledujúce knižnice:

```bash
pip install torch torchvision matplotlib scikit-learn
```

## Postup spustenia

Všetky príkazy spúšťajte z **koreňového priečinka repozitára**:

1. **Natrénovanie všetkých troch modelov** (15 epôch, Adam `lr=0.001`, `CrossEntropyLoss`, `batch_size=64`):
   ```bash
   python src/train.py
   ```
   Uloží najlepšie váhy podľa validačnej straty do `checkpoints/`, históriu epôch do `results/metrics/` a krivky učenia do `results/plots/`.

2. **Vyhodnotenie najlepších modelov na testovacej množine:**
   ```bash
   python src/evaluate.py
   ```
   Načíta uložené váhy z `checkpoints/`, vypočíta testovaciu presnosť a Macro F1 do `results/metrics/test_results.csv` a vygeneruje matice zámen a ukážky chýb do `results/plots/`.

3. **Voliteľná kontrola dát a architektúr:**
   ```bash
   python src/dataset.py   # vypise statistiky datasetu a zobrazi ukazku kazdej triedy
   python src/models.py    # vypise vystupne rozmery a pocty parametrov modelov
   ```

## Výsledky na testovacej množine

| Model | Počet parametrov | Testovacia presnosť | Macro F1 |
|---|---:|---:|---:|
| `MLP` | 101 770 | 88,25 % | 0,8827 |
| `CNN` | 50 186 | 91,12 % | 0,9103 |
| `CNN_Dropout` | 50 186 | **91,53 %** | **0,9147** |

## Reprodukovateľnosť

- Rozdelenie trénovacej množiny (50 000 trénovacích / 10 000 validačných obrázkov), inicializácia váh modelov aj miešanie trénovacích dávok používajú pevnú počiatočnú hodnotu `42`.
- Testovacia množina (10 000 obrázkov) sa nepoužíva počas trénovania ani pri výbere najlepšieho modelu.
