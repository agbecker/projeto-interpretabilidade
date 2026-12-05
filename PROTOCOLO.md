# Protocolo experimental

**Pergunta:** de que maneira as representações internas de uma classe de referência variam em relação às demais classes das quais ela precisa ser diferenciada?

**Hipótese:** a representação da referência é mais simples, apoiada em atalhos, quando ela é diferenciada de classes muito distintas, e mais detalhada quando é diferenciada de classes muito similares.

**Escopo:** este protocolo vale para os três datasets: sintético, CIFAR-100 e Fruits-360. Uma análise só entra no relatório principal se for feita nos três. Análises específicas de um dataset ficam na [seção 7](#7-fora-do-núcleo).

Os itens marcados com **[decidir]** ainda dependem de decisão do grupo. Eles estão reunidos no [fim do documento](#decisões-pendentes).

---

## 1. Desenho das condições

### 1.1 Lógica: adição de um rival por vez

Só a **referência** (a maçã) é fixa entre as classes estudadas. Cada condição acrescenta **um único rival** a uma **base** comum, e o efeito desse rival é a diferença entre a base e a base com ele.

| condição | classes | K | papel |
|---|---|---|---|
| **base** | referência · âncora · outros | 3 | controle de todos os efeitos |
| **nulo** | referência · âncora · **segunda âncora** · outros | 4 | efeito de "mais uma classe", sem semelhança |
| **base + X** (uma por rival) | referência · âncora · **X** · outros | 4 | efeito do rival X |

- **Âncora neutra:** uma classe fixa, sem cor, forma, textura, categoria ou contexto em comum com a referência. Ela existe só para a base não ser binária. O efeito dela não é medido, e isso vai para o texto como limitação.
- **Controle nulo:** acrescentar qualquer classe muda o número de classes, a fração de imagens da referência no treino e o número de passos de otimização. O nulo acrescenta uma **segunda âncora neutra** e mede esse efeito sozinho. O efeito de um rival é sempre lido **descontado do nulo**.
- **"Outros":** a classe "nem A nem B" está em todas as condições do núcleo. Assim, a referência é sempre aprendida contra o resto do mundo, e não só pela negação das classes do treino. O efeito de "outros" é um fator secundário (seção 1.4).

> **Por que adição e não remoção.** Na remoção (tirar um rival de uma condição com todos), o efeito de X é condicional aos demais. Se dois rivais exigem o mesmo atributo, por exemplo dois rivais vermelhos, cada um esconde o efeito do outro. Na adição, cada rival entra sozinho, então os efeitos não se mascaram e podem ser comparados diretamente. As tarefas também ficam menores (3 e 4 classes), o que deixa o piso de ruído entre sementes mais alto e o teste mais sensível. A contrapartida é que cada efeito é medido num **contexto mínimo**: ele não diz se o rival ainda importa quando há outros rivais presentes.

> **Por que vários rivais, e não um por papel.** Com uma única classe por tipo de semelhança, o papel fica confundido com a classe: um efeito grande do pimentão pode vir do pimentão, e não de "ser um rival de cor". Com vários rivais, ordenados por semelhança, a hipótese vira uma **relação dose–resposta**: o efeito deve crescer com a semelhança.

### 1.2 Semelhança definida a priori

A semelhança de cada rival com a referência **não é medida**. Ela é um **ranking definido a priori**, registrado neste documento antes do treino e não alterado depois. Na análise, ele entra como uma variável ordinal (seção 5).

**Limitação:** se a previsão falhar, não dá para separar "a hipótese está errada" de "o ranking estava errado". Isso deve ser discutido.

### 1.3 Classes por dataset

#### CIFAR-100 (definido)

| papel | classe |
|---|---|
| referência | `apple` |
| âncora | `bus` |
| segunda âncora (nulo) | `keyboard` |
| sondas parecidas (nunca treinadas) | `poppy`, `rose`, `tulip` |

| ranking | rival | o que compartilha com a maçã |
|---|---|---|
| 1 | `pear` | categoria, forma, cor parcial, textura |
| 2 | `sweet_pepper` | cor vermelha, brilho, alimento |
| 3 | `orange` | forma redonda, fruta |
| 4 | `mushroom` | forma arredondada, alimento |
| 5 | `bowl` | forma redonda, contexto de mesa |
| 6 | `lobster` | cor vermelha |
| 7 | `clock` | contorno redondo |
| 8 | `cloud` | nada |

São 10 condições: base, nulo e 8 rivais.

#### Fruits-360 (definido)

Classes do dataset (variedades do Fruits-360 entre parênteses; cada classe é equilibrada entre as suas variedades):

| papel | classe |
|---|---|
| referência | maçã (as 8 variedades: *Apple Braeburn*, *Crimson Snow*, *Golden*, *Granny Smith*, *Pink Lady*, *Red*, *Red Delicious*, *Red Yellow*) |
| âncora | ~~**[decidir]**~~ *Walnut* (noz) |
| segunda âncora (nulo) | ~~**[decidir]**~~ *Pineapple* (abacaxi) |
| sondas parecidas | cereja (*Cherry*, *Cherry Wax Red*), romã (*Pomegranate*) |

| ranking | rival | o que compartilha com a maçã |
|---|---|---|
| 1 | pera (as 8 variedades de *Pear*) | categoria, forma, cor parcial, textura |
| 2 | tomate (*Tomato*, *Tomato Heart*, *Tomato Maroon*, *Tomato Cherry Red*) | cor vermelha, forma redonda, brilho |
| 3 | pimentão vermelho (*Pepper Red*) | cor vermelha, brilho |
| 4 | laranja (*Orange*) | forma redonda, fruta |
| 5 | morango (*Strawberry*) | cor vermelha, fruta |
| 6 | batata vermelha (*Potato Red*, *Potato Red Washed*) | cor e forma parciais |
| 7 | couve-flor (*Cauliflower*) | forma arredondada |
| 8 | ~~**[decidir]**: uma classe sem nada em comum~~ milho (*Corn*) | nada: alongado, amarelo, em grãos, não é fruta |

O ranking proposto foi mantido como estava (ele é definido a priori e não deve ser ajustado pelos resultados preliminares). O milho foi escolhido como 8º rival por não ter cor, forma, textura nem categoria em comum com a maçã e por ter imagens suficientes (o gengibre, *Ginger Root*, tem só 297 de treino). Implementação: `fruits360/protocolo/frutas.py`.

#### Sintético **[decidir]**

O sintético é o único dataset em que cor e forma variam de forma **independente e controlada**. Por isso, nele os rivais formam uma **grade de dois eixos**, em vez de um ranking:

- **referência:** círculo vermelho;
- **eixo de cor:** diferença de matiz em relação à referência de 0°, 30°, 90° e 180°;
- **eixo de forma:** círculo, elipse e quadrado;
- **rivais:** as 11 combinações da grade, excluindo a própria referência (0°, círculo);
- **âncora e segunda âncora:** formas fora do eixo de forma e sem cor (cinza), por exemplo uma cruz e um triângulo **[decidir]**;
- **"outros":** formas e cores fora dos dois eixos **[decidir]**.

São 13 condições: base, nulo e 11 rivais.

### 1.4 Fator secundário: "outros"

O efeito de "outros" é medido **só nos dois extremos do ranking** (o rival 1 e o último), para não dobrar o número de redes:

| condição | classes | K |
|---|---|---|
| rival 1 sem "outros" | referência · âncora · rival 1 | 3 |
| último rival sem "outros" | referência · âncora · último rival | 3 |

- **Efeito de "outros" dado X:** "base + X" contra "base + X sem outros".
- **O que testa:** se a ausência de "outros" favorece atalhos, e se isso acontece mais com o rival distante.
- **No sintético**, os extremos são o rival de 0° em quadrado (só cor em comum) e o de 180° em quadrado (nada em comum) **[decidir]**.

### 1.5 Regras

- **O efeito de X** é sempre a comparação entre a **base** e a **base + X**. O **efeito líquido** é esse efeito menos o do nulo.
- **Comparar rivais** é comparar efeitos líquidos, cada um medido contra a mesma base. Duas condições "base + X" e "base + Y" **nunca** são comparadas diretamente, porque isso seria uma troca de rivais.
- **Nenhuma tarefa é binária:** o mínimo são 3 classes.
- **Custo por dataset:** CIFAR-100 e Fruits-360 têm 12 condições (10 + 2 sem "outros"); o sintético tem 15 (13 + 2). Com 5 sementes, são 60 a 75 redes por dataset.

## 2. Dados

- **Mesmas imagens em todas as condições:** cada classe usa o mesmo conjunto de treino, validação e teste, sorteado com semente fixa e guardado em cache, como já fazem `cifar100/frutas.py` e `fruits360/f360.py`.
- **Classes equilibradas:** todas as classes têm o mesmo número de imagens, incluindo "outros". **[decidir]** o N por dataset.
  - Fruits-360 (decidido): 450 imagens de treino por classe (405 de treino + 45 de validação) e 150 de teste. O limite é a laranja, que tem só 479 imagens de treino no dataset.
- **"Outros"** é um pool fixo de classes neutras, com os mesmos exemplos em todas as condições. Ele exclui:
  - a referência, as âncoras e **todos** os rivais;
  - as classes usadas como sonda (seção 4.5);
  - classes muito parecidas com a referência.
- **Pendências por dataset:**
  - CIFAR-100: `bowl`, `clock`, `lobster`, `bus` e `keyboard` estão no pool atual. Elas entram em `EXCLUIDAS_DE_OUTROS`, e o sorteio das 40 classes é refeito.
  - ~~Fruits-360: revisar o pool, que hoje contém *Quince* (marmelo, de forma parecida com a maçã) e *Limes* (lima, um cítrico), e tirar dele as âncoras escolhidas.~~ Feito: o pool tem 30 classes (`POOL_OUTROS` em `fruits360/protocolo/frutas.py`). Saíram *Quince*, *Limes*, as âncoras (*Walnut*, *Pineapple*), o milho (rival 8) e as classes do mesmo tipo de uma âncora ou de um rival (as outras nozes e as outras batatas).
  - Sintético: "outros" e a grade de rivais ainda precisam ser gerados em `dataset_sintetico.py`. As classes atuais misturam forma e cor (o triângulo é sempre verde, o quadrado sempre azul e o círculo sempre vermelho).

## 3. Treino

- **Arquitetura:** a VGG16-BN do `common.py`.
- **Hiperparâmetros**, os do `base.ipynb`:
  - otimizador: SGD com Nesterov, lr 0,05, agenda OneCycle;
  - lote 128, dropout 0,5;
  - augmentation: recorte com margem + espelhamento;
  - AMP ligado.
- **Mesmo número de passos de otimização em todas as condições.** Uma tarefa com mais classes tem mais imagens por época. Com o número de épocas fixo, ela também teria mais passos de treino. O número de passos é fixado pelo da condição de 4 classes com 200 épocas, e as condições de 3 classes treinam pelo mesmo número de passos. **Implementação:** o número de épocas de cada condição é ajustado para dar esse total, e a agenda OneCycle é esticada para essas épocas. No CIFAR-100, são 3000 passos: 200 épocas com 4 classes (15 lotes por época) e 273 épocas com 3 classes (11 lotes por época). No Fruits-360, são 2600 passos: 200 épocas com 4 classes (13 lotes por época) e 260 épocas com 3 classes (10 lotes por época).
- **Sementes:** 5 sementes (0 a 4). A semente muda a inicialização, a ordem dos lotes e o augmentation. A divisão dos dados é fixa.
- **Resolução:** uma por dataset no núcleo. **[decidir]**: sintético ?, CIFAR-100 32 px, Fruits-360 96 px.
  - Fruits-360 (decidido): 96 px, a resolução em que detalhes como o "pescoço" da pera apareceram nos resultados preliminares.
  - O sintético hoje usa 256 px, 30 épocas e uma única semente, e precisa ser alinhado ao restante.
- **Checkpoint analisado:** o da **última época**, para que todas as redes estejam no mesmo ponto do treino.
- **Arquivos por rede:** `config.json`, `history.json`, `test_metrics.json` e os pesos, em `runs/<condição>/semente<k>/`. Os pesos são exportados para `models/`.

## 4. Análises do núcleo

São feitas nos três datasets, nesta ordem. Cada análise responde a uma parte da hipótese:

| análise | pergunta |
|---|---|
| 4.1 desempenho | as redes aprenderam a tarefa? |
| 4.2 CKA | **quanto** a representação da referência muda com cada rival? |
| 4.3 dependência de pistas | **qual atributo** a rede usa para reconhecer a referência? |
| 4.4 complexidade | a representação fica **mais simples ou mais detalhada**? |
| 4.5 especificidade | o que muda no **comportamento**? |

### 4.1 Desempenho

- Acurácia global e por classe, como média ± desvio-padrão sobre as sementes.
- Matriz de confusão, com foco na linha e na coluna da referência: com quem ela é confundida.
- **Critério de exclusão:** uma rede com acurácia da referência abaixo de **[decidir]** (por exemplo, 0,7) é registrada, mas não entra nas análises.

### 4.2 CKA: quanto a representação muda

Usar `cka/cka.py`.

- **Imagens:** as de **teste da referência**. O conjunto é fixo e idêntico para todas as redes.
- **Medida:** CKA linear debiased, camada a camada (conv1_1 … conv5_3, fc1, fc2), com o mapa de ativação inteiro achatado.
- **Piso de ruído:** o CKA entre as sementes de uma mesma condição (`cka.piso`).
- **Efeito do rival X:**

  > Δ(X) = CKA médio dentro das condições − CKA médio entre "base" e "base + X"
  >
  > Δ líquido(X) = Δ(X) − Δ(nulo)

  - O p-valor de cada Δ vem do teste de permutação exato (`cka.teste_permutacao`). Com 5 + 5 redes há 126 divisões possíveis, então o menor p é 1/126 ≈ 0,008.
  - Reportar também o critério conservador: todos os pares entre condições ficam abaixo de todos os pares dentro delas.
- **Efeito de "outros":** Δ entre "base + X" e "base + X sem outros", para os dois extremos (seção 1.4).
- **Figura padrão:** Δ líquido por camada, uma linha por rival, colorida pela posição no ranking.

### 4.3 Dependência de pistas: qual atributo a rede usa

Cada transformação tira uma pista das imagens de teste da referência e mantém as outras. Se o acerto cai muito, a pista era usada.

- **Cor:** tons de cinza e rotação de matiz.
- **Forma:** blocos embaralhados, que mantêm cor e textura locais.
- **Textura:** desfoque, que mantém cor e forma.
- **Conflito de pistas:** imagens com a cor de uma classe e a forma de outra. Elas mostram qual pista decide quando as duas discordam. No sintético, a grade de estímulos já faz isso por construção.
- **Medida:** a queda de acerto por pista, em cada condição. O efeito de X é a diferença entre "base + X" e a base, descontado o nulo.
- Implementação de referência: `transformacoes()` e `sinteticos()` em `cifar100/analises.py`.

### 4.4 Complexidade: mais simples ou mais detalhada

- **Dimensionalidade efetiva:** a *participation ratio* das ativações da referência, nas mesmas camadas do CKA. Uma representação mais detalhada deve ocupar mais dimensões.
- **CRAFT** (`conceitos/craft_xplique.py`):
  - a mesma camada **[decidir]** (por exemplo, conv5_3) e o mesmo número de conceitos k **[decidir]** em todos os datasets, com o recorte proporcional à resolução;
  - imagens: as de teste da referência classificadas corretamente, partindo do mesmo conjunto base em todas as redes;
  - só são interpretados os conceitos consistentes entre as sementes, como em `conceitos/craft_sementes.ipynb`;
  - **medida de complexidade:** o número de conceitos necessários para explicar 90% da importância;
  - **rotulagem:** cada conceito recebe um rótulo de um vocabulário fixo (*cor*, *forma/contorno*, *textura*, *parte*, *fundo/contexto*). Duas pessoas rotulam **sem saber a condição**, e os desacordos são reportados.

### 4.5 Especificidade: o efeito no comportamento

- **Sondas:** classes que nunca entram em nenhum treino, em dois grupos:
  - **parecidas com a referência** (vermelhas e/ou redondas): papoula, rosa e tulipa no CIFAR-100; cereja e romã no Fruits-360; formas e cores próximas da grade no sintético **[decidir]**;
  - **neutras:** as demais classes fora do treino e fora de "outros".
- **Medida:** a fração de cada grupo classificada como referência, e a margem da referência, como média ± desvio-padrão sobre as sementes.
- **Linha de base:** o acaso, que é 1 / número de classes da condição.
- Implementação de referência: `especificidade()` em `cifar100/analises.py`.

## 5. Estatística e relatório

- Todos os números aparecem como média ± desvio-padrão sobre as 5 sementes.
- **Teste principal (dose–resposta):** a correlação de Spearman entre a posição do rival no ranking e o efeito líquido, com teste de permutação sobre os rivais.
  - **Camadas principais, fixadas antes:** `conv5_3` e `fc1`. As outras camadas são reportadas como descritivas, para não multiplicar testes.
  - **No sintético,** no lugar do ranking: uma regressão do efeito líquido contra a distância de cor e a distância de forma.
- **Todos** os testes feitos são reportados, inclusive os sem efeito. Não vale escolher depois só as camadas ou condições "boas".
- Os três datasets recebem as mesmas tabelas e figuras, na mesma ordem: 4.1 → 4.5.

## 6. Previsões

As previsões são registradas antes de rodar.

| # | previsão | análise |
|---|---|---|
| P1 | O efeito líquido diminui ao longo do ranking: quanto mais parecido o rival, mais a representação da referência muda (Spearman negativo entre posição e efeito) | 4.2 |
| P2 | Os efeitos se concentram nas camadas finais | 4.2 |
| P3 | O nulo tem efeito pequeno, e os rivais do topo do ranking ficam acima dele | 4.2 |
| P4 | Rivais que compartilham a cor (pimentão, lagosta, tomate, morango; no sintético, matiz próximo) reduzem a dependência da cor e aumentam a da forma ou da textura | 4.3 |
| P5 | Rivais que compartilham a forma (laranja, relógio; no sintético, círculo com outro matiz) aumentam a dependência da cor | 4.3 |
| P6 | No sintético, a dependência da forma cresce quando a distância de cor diminui, e a dependência da cor cresce quando a distância de forma diminui | 4.3 |
| P7 | A complexidade da representação (dimensionalidade efetiva e número de conceitos) cresce com a semelhança do rival; o nulo fica no nível da base | 4.4 |
| P8 | Com o rival mais parecido, aparecem conceitos de *parte* (cabo) e de *forma/contorno* fino | 4.4 |
| P9 | Sem "outros", mais sondas são classificadas como referência, e o aumento é maior com o rival distante do que com o parecido | 4.5 |

## 7. Fora do núcleo

Estas análises só são feitas depois que 4.1 a 4.5 estiverem prontas nos três datasets.

- Resolução (32 contra 96 px) e o controle em tons de cinza, no Fruits-360, só nos extremos do ranking.
- Visualização de features e de canais.
- Tipicidade: quais imagens da referência cada modelo considera mais típicas.
- Os resultados preliminares no Fruits-360 (branch `feat/fruits360`) ficam registrados aqui como evidência exploratória. Naquele desenho, a laranja era fixa e o rival era trocado:
  - contra o tomate, a rede usa textura;
  - contra o morango, usa forma;
  - contra a pera, usa forma só em 96 px.
- As redes dos desenhos anteriores do CIFAR-100 ficam em `cifar100/runs/legado/`.

## Decisões pendentes

1. ~~Fruits-360: as âncoras, o oitavo rival e a confirmação do ranking.~~ Decidido: noz e abacaxi, milho como 8º rival, ranking mantido (seção 1.3).
2. Sintético: as âncoras, a composição de "outros", as sondas e os extremos para o fator "outros".
3. A resolução e o N de imagens por classe em cada dataset. Detalhes finos como o "pescoço" da pera podem exigir uma resolução maior (no Fruits-360, só apareceram em 96 px).
   - ~~Fruits-360~~ Decidido: 96 px; 450 imagens de treino (405 + 45 de validação) e 150 de teste por classe (seções 2 e 3). Faltam os outros datasets.
4. ~~A implementação do número fixo de passos de otimização.~~ Decidido: as épocas são ajustadas por condição (seção 3).
5. A camada e o k do CRAFT.
6. O limiar de exclusão por acurácia.
7. ~~Revisar o pool de "outros" do Fruits-360 (*Quince*, *Limes*).~~ Feito (seção 2).
