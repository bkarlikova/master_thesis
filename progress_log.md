# Motivace

- **Problém:** ONNX Runtime Web je obecný, takže i kvůli malému modelu se stahuje celý runtime
- **Nápad:** zkompilovat konkrétní model do samostatného WASM modulu, který obsahuje jen potřebné operace a váhy
- **Proč WASM:** stejný soubor běží v prohlížeči, v Node.js i na různých procesorech, a to izolovaně
- **Pro koho:** malé jednoúčelové modely (u velkých jsou signifikantní váhy)
- **Co nevíme:** kolik se ušetří na velikosti a době načtení, co to udělá s rychlostí inference a od jaké velikosti modelu se výhoda ztrácí

# Progress log

## 23. 11.

- jednoduchý trénovací cyklus pro Iris v PyTorchi, uložení modelu, ukázka inference
- testovací modely (feedforward, RNN, GRU) exportované do ONNX

### Úkoly do příště:

- Porozumět ONNX formátu a popsat ho vlastními typy v OCamlu

## 30. 11.

- rozdělení na graph representation a logical componens
- k čemu je source?
  - Ten rozhoduje, zda tensor má nebo nemá hodnoty
- vstupy nodů: je vstup jiný node? → ne, vstupy a výstupy jsou jména tensorů
- DAG: vrcholy = operace, hrany = tensory

### Úkoly do příště:

- Opravdu porozuměnt ONNX struktuře, umět zrekonstruovat DAG, definotvat co jsou vrcholy a co jsou hrany

## 7. 12.

- Mám návrh IR Ocamlu
  - problémy: co drží hodnoty? a co jsou předpřipravené typy? kde se budou definovat operace jako Gemm, Relu, Sigmoid?
  - vrcholy jsou operace a hrany jsou názvy tensorů – potřebujeme sestavovat ten graf? potřebujeme popisovat hrany? (validní model přece nebude volat tensor, který ještě neexistuje)

### Úkoly do příště:

- Vytvořit program, který načte onnx a vytvoří spustitelný zdroják v Pythonu
  - neřeší paměť
  -

## 14. 12.

- hotový codegen do pythonu
  - načtu ONNX soubor v Ocamlu, převedu jej do vlastního IR a potom vygeneruju spustiitelný kód v Pythonu
  - používám sadu předpřipravených funkcí pro `Add`, `Multiply`, `Relu`, atd.
  - neřeším paměť
  - tensory mají jen dva typy – pokud je typ `Weight`, pak tento atribut zároveň drží pole vah

### Úkoly do příště:

- Vytvořit obdobný codegen ale už do WASM
- Napsat si funkci, která pronásobí dva tensory ve WASM
- https://learnxinyminutes.com/wasm/
- https://developer.mozilla.org/en-US/docs/WebAssembly/Guides/Understanding_the_text_format

## 16. 12. (schůzka s Tomášem Pevným)

- je dúleité mít výzkumnou otázku, ne software
- není nutné přijít s něčím novým nebo lepším, ale je důležité to porovnat
- je důležité vědět proč to dává smysl

---

- https://github.com/ONNC/onnc-wasm
- https://arxiv.org/pdf/2402.05981

## 22. 12.

- naimplemnetovat ONNX do WASM (bez SIMD)
- začít psát report
- Udělat srovnání s ONNX Runtime dle velikosti

### Odkazy

- https://github.com/kraiskil/onnx2c
  - ONNX → C pro mikrokontroléry, nejbližší existující projekt; možný druhý baseline (ONNX → C → WASM)
