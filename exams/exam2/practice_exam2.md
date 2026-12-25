# Övningstentamen 2 - Konvolutionella neurala nätverk och testning

## Information
Det här är en **frivillig övning**. Den lämnas inte in, redovisas inte och påverkar inte betyget i
någon av kurserna. Den övar det som gås igenom i **L12–L16** samt enhets- och komponenttestning från
kursen **Mjuk- och hårdvarutestning**, i samma form som det praktiska provet. Den är särskilt
användbar för den som bygger ett CNN i Fas 2 av **P03**.

Gör så många av uppgifterna ni vill, enskilt eller i par. Uppgift 1–3 behandlar de enskilda lagren
och görs med fördel först; uppgift 4–5 behandlar hela nätverket och är svårare. Det finns inget
lösningsförslag, men testsviten och demoprogrammet visar när ni är klara, se
[Självkontroll](#självkontroll).

---

## Uppgiften i korthet
Katalogen [code](./code) innehåller ett komplett konvolutionellt neuralt nätverk: de
konvolutionella lagren `Conv` och `MaxPool`, flatten-lagret `Flatten`, dense-lagret `Dense`,
orkestreringen `Cnn` samt stubbar och en factory. Koden kompilerar, men **åtta buggar har medvetet
planterats**:
* **Två i `Conv`**, i [source/ml/conv_layer/conv.cpp](./code/source/ml/conv_layer/conv.cpp).
* **Två i `MaxPool`**, i
  [source/ml/conv_layer/max_pool.cpp](./code/source/ml/conv_layer/max_pool.cpp).
* **Två i `Flatten`**, i
  [source/ml/flatten_layer/flatten.cpp](./code/source/ml/flatten_layer/flatten.cpp).
* **Två i `Cnn`**, i [source/ml/cnn/cnn.cpp](./code/source/ml/cnn/cnn.cpp).

Er uppgift är att skriva tester för koden, hitta buggarna via de testfall som misslyckas, och rätta
dem:

1. Skriv vanliga testfall för lagrens beteende, ett per beräkning. Ett test av `feedforward()` i
   `Conv` räknar exempelvis ut den förväntade utdatan ur lagrets egna `kernel()` och `bias()`, och
   jämför mot det lagret faktiskt gav.
2. Kör testerna. De som misslyckas pekar ut var buggarna sitter.
3. Rätta buggen.
4. Kör testerna igen; nu ska de gå igenom.

Ni skriver alltså inga testfall som är särskilt konstruerade för en viss bugg, utan helt vanliga
testfall som kontrollerar att koden gör det den ska.

---

## Kom igång
Hämta testramverket, en gång, i repots rotkatalog:

```bash
git submodule update --init --recursive
```

Bygg och kör programmet i katalogen [code](./code):

```bash
make
```

Programmet tränar nätverket på fyra små bildmönster och predikterar sedan med vart och ett av dem.
**Just nu misslyckas träningen** och programmet skriver ut `Training failed!`; det är det första
av flera symptom, och tar er inte hela vägen. Bygg och kör testsviten i katalogen
[code/test](./code/test):

```bash
make
```

Testsviten innehåller åtta exempeltester som samtliga går igenom. De visar hur ramverket används
och avslöjar ingen av buggarna.

---

## Så ska lagren fungera
Buggarna går bara att hitta om ni vet vad koden borde göra. Följande gäller i denna kodbas:
* **`Conv`** använder zero-padding, så utdatan har samma storlek som indatan. Varje utdatavärde är
  `bias` plus summan av kernelns värden multiplicerade med motsvarande värden i den paddade
  indatan, varefter aktiveringsfunktionen appliceras.
* **`MaxPool`** använder icke-överlappande pooling, dvs. steglängden är lika med poolstorleken.
  Varje utdatavärde är det största värdet i sitt block. Vid backpropagation går gradienten enbart
  till den position i blocket som bidrog med maxvärdet.
* **`Flatten`** läser indatan radvis: element `[i][j]` hamnar på index `i * storlek + j` i
  utdatavektorn. Backpropagation gör samma sak baklänges.
* **`Cnn`** kedjar lagren: conv, pooling, flatten, dense. Kontrakten för `train()`, `inputSize()`
  och `outputSize()` står i [cnn.h](./code/include/ml/cnn/cnn.h).

### Viktigt
* **Ändra enbart det som är trasigt.** Följande är korrekt och ska lämnas orört: samtliga
  interface, samtliga stubbar, `Dense`, `factory`, `utils`, `random`, `main.cpp` samt makefilerna.
  Samtliga åtta buggar ligger i de fyra filer som räknas upp ovan.
* **`Conv` exponerar sina parametrar** via `kernel()` och `bias()`, så att ett förväntat värde kan
  räknas ut direkt ur lagret. `MaxPool` och `Flatten` har inga parametrar alls och är därmed helt
  förutsägbara.
* **Stubbarna är till för `Cnn`.** Med `factory::Stub` byggs nätverket av stubblager med känt
  beteende, så att ett misslyckat testfall bara kan bero på `Cnn` självt.
* Felmeddelanden som `Dimension mismatch` skrivs ut av de testfall som medvetet anropar med
  felaktiga argument. De betyder alltså inte att ett test har misslyckats.
* Koden behöver ej kommenteras.

---

## Uppgifter

### **1.** Unit-tester för lagren: beräkningarna
Skriv testfall som kontrollerar att lagren räknar rätt, i katalogen [code/test](./code/test).
Räkna ut det förväntade värdet i testet, och jämför med vad lagret gav:
* **`Conv`:** `feedforward()` mot `bias()` plus kernelns bidrag, samt `backpropagate()` och
  `optimize()`, exempelvis genom att läsa av `bias()` före och efter optimeringen.
* **`MaxPool`:** `feedforward()` mot blockens maxvärden, och `backpropagate()` mot
  gradienterna på maxvärdenas positioner.
* **`Flatten`:** `feedforward()` och `backpropagate()` mot den radvisa ordningen.

Använd `act_func::Type::None` i `Conv` när ni vill jämföra mot den viktade summan utan filtrering,
och en indata där värdena skiljer sig åt, exempelvis en stigande talföljd. Symmetrisk indata döljer
flera av felen.

---

### **2.** Unit-tester för lagren: dimensionskontroller
Samtliga lager ska avvisa indata och gradienter av fel storlek och returnera `false`, och returnera
`true` för rätt storlek. Exempeltesterna `Conv.FeedforwardChecksInputSize` samt
`Flatten.FeedforwardChecksInputSize` visar mönstret. Skriv motsvarande testfall för `backpropagate()`
i samtliga tre lager.

---

### **3.** Rätta buggarna i lagren
Rätta de sex buggarna i lagren, så att testfallen från uppgift 1 och 2 går igenom.

---

### **4.** Komponenttester för `Cnn`
Skriv komponenttester för `ml::cnn::Cnn` med `factory::Stub`, så att testerna är oberoende av
lagrens matematik. Jämför mot kontraktet i [cnn.h](./code/include/ml/cnn/cnn.h), och täck bland
annat `train()` med ogiltiga argument samt `inputSize()` och `outputSize()`, även efter att ett
extra dense-lager har lagts till med `addDenseLayer()`.

---

### **5.** Rätta buggarna i `Cnn`
Rätta båda buggarna, så att testfallen från uppgift 4 går igenom.

---

## Självkontroll
När samtliga åtta buggar är rättade ska testsviten gå igenom, och demoprogrammet ska träna utan
felmeddelande och prediktera rätt mönster.

Kan ni dessutom svara på följande har ni förstått övningen:
* Vad gjorde koden fel i respektive bugg, och vad ändrar er rättning?
* Vilket av era testfall fångar buggen, och varför gör det det?
* Varför används `act_func::Type::None` i testerna av `Conv`, varför är indatan osymmetrisk, och
  varför testas `Cnn` med stubbar i stället för riktiga lager?
* Vad händer om en av rättningarna tas bort och testsviten körs igen?

---
