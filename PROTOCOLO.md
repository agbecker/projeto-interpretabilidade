# Protocolo experimental

**Pergunta:** de que maneira as representações internas de uma classe de referência variam em relação às demais classes das quais ela precisa ser diferenciada?

**Escopo:** este protocolo vale para os três datasets: sintético, CIFAR-100 e Fruits-360. Uma análise só entra no relatório principal se for feita nos três. Análises específicas de um dataset ficam na [seção 7](#7-fora-do-núcleo).

Os itens marcados com **[decidir]** ainda dependem de decisão do grupo. Eles estão reunidos no [fim do documento](#decisões-pendentes).

---

## 1. Desenho das condições

Os rivais são escolhidos **por papel**, não por nome. Assim, o mesmo desenho se aplica aos três datasets.

| papel | sintético | CIFAR-100 | Fruits-360 |
|---|---|---|---|
| **referência (R)** | círculo vermelho | apple | maçã |
| **rival de cor (Rc)**: mesma cor, forma diferente | quadrado vermelho | sweet_pepper | tomate |
| **rival de forma (Rf)**: mesma forma, cor diferente | círculo azul | orange | laranja |
| **rival próximo (Rp)**: parecido em vários atributos ao mesmo tempo | oval vermelho **[decidir]** | pear | pera |
| **rival distante (Rd)**: pouco em comum | triângulo verde | cloud | couve-flor |

**Por que há um rival próximo.** Rc, Rf e Rd compartilham no máximo um atributo com a referência. Contra cada um deles, ainda existe um atalho de um único atributo: forma contra Rc, cor contra Rf, qualquer pista contra Rd. Esses três rivais respondem **qual atributo** a rede usa.

O rival próximo responde **quanta semelhança** a rede consegue resolver, que é a afirmação central da hipótese: contra classes muito similares, a representação fica mais detalhada. A pera é o vizinho mais próximo da maçã:
- é da mesma categoria (pomácea, com cabo, casca lisa e brilho parecido);
- tem cores que se sobrepõem às da maçã (verde, amarela, avermelhada);
- tem uma forma que difere só no detalhe do "pescoço".

Contra ela, nenhum atributo sozinho basta. No sintético, o equivalente é uma forma da mesma cor que difere da referência só num detalhe de contorno, como um oval ou um círculo com entalhe **[decidir]**.

**Custo e limitação.** O rival próximo mistura cor, forma e textura. Um Δ(Rp) grande mostra que a semelhança importa, mas não diz qual atributo pesou. Essa interpretação fica a cargo do CRAFT (4.3) e das sondas (4.4).

**O que se mede: o efeito de um rival, não o efeito de uma troca.** O efeito do rival X é a mudança na representação da referência causada **pela presença de X**, com todas as outras classes iguais. Para isso, cada condição experimental tira **um** rival de uma condição de controle (a completa) e não põe nenhum outro no lugar. A única diferença entre as duas é X.

Uma **troca** compara duas condições em que um rival sai e outro entra ao mesmo tempo. Por exemplo, "sem Rc" contém Rf e "sem Rf" contém Rc. Nesse caso, o efeito de X fica misturado com o de Y, e não há como separá-los. Por isso, trocas não são usadas para medir efeitos.

**Condições:** uma condição de controle (a completa) e uma condição de remoção para cada rival. Cada uma é treinada **com e sem "outros"**. Isso dá 10 condições × 5 sementes = **50 redes por dataset**.

| condição | classes | papel na análise | sem "outros" | com "outros" |
|---|---|---|---|---|
| completa | R + Rc + Rf + Rp + Rd | controle de todos os efeitos | ✓ | ✓ |
| sem Rc | R + Rf + Rp + Rd | efeito de Rc = completa × sem Rc | ✓ | ✓ |
| sem Rf | R + Rc + Rp + Rd | efeito de Rf = completa × sem Rf | ✓ | ✓ |
| sem Rp | R + Rc + Rf + Rd | efeito de Rp = completa × sem Rp | ✓ | ✓ |
| sem Rd | R + Rc + Rf + Rp | efeito de Rd = completa × sem Rd | ✓ | ✓ |

**Regras:**
- **O efeito de X** é sempre "completa" contra "sem X", dentro do mesmo mundo (com ou sem "outros"). As duas condições diferem só pela presença de X.
- **Comparar rivais** significa comparar os seus efeitos, Δ(X) contra Δ(Y), em que cada efeito foi medido contra o mesmo controle.
  - Nunca comparar diretamente duas condições de remoção ("sem X" contra "sem Y"): isso é uma troca.
- **Interpretação:** cada efeito é **condicional aos demais rivais**. Ele mede o que X acrescenta quando os outros já estão presentes. Se X e Y exigirem os mesmos atributos (por exemplo, Rc e Rp, ambos vermelhos no sintético), o efeito de cada um pode ser menor do que seria sozinho, porque o outro já cobre parte do trabalho. Isso faz parte do resultado e deve ser discutido.
- Nenhuma tarefa é binária: o mínimo são 4 classes.
- O efeito de "outros" é tratado como **resultado**, não como premissa. Ele é medido da mesma forma: "completa com outros" contra "completa sem outros".

## 2. Dados

- **Mesmas imagens em todas as condições:** cada classe usa o mesmo conjunto de treino, validação e teste, sorteado com semente fixa e guardado em cache, como já fazem `cifar100/frutas.py` e `fruits360/f360.py`.
- **Classes equilibradas:** todas as classes têm o mesmo número de imagens, incluindo "outros". **[decidir]** o N por dataset.
- **"Outros"** é um pool fixo de classes neutras, com os mesmos exemplos em todas as condições. Ele exclui:
  - a referência;
  - os rivais;
  - as classes usadas como sonda (seção 4.4);
  - classes muito parecidas com a referência.
- **Pendências por dataset:**
  - Fruits-360: revisar o pool, que hoje contém *Quince* (marmelo, de forma parecida com a maçã) e *Limes* (lima, um cítrico).
  - Sintético: "outros" ainda precisa ser criado, por exemplo com formas e cores que não pertencem a nenhum papel.
- **Sintético:** as classes atuais misturam forma e cor. O triângulo é sempre verde, o quadrado sempre azul e o círculo sempre vermelho. Para separar os papéis, `dataset_sintetico.py` precisa gerar as classes da tabela da seção 1.

## 3. Treino

- **Arquitetura:** a VGG16-BN do `common.py`.
- **Hiperparâmetros**, os do `base.ipynb`:
  - otimizador: SGD com Nesterov, lr 0,05, agenda OneCycle;
  - 200 épocas, lote 128, dropout 0,5;
  - augmentation: recorte com margem + espelhamento;
  - AMP ligado.
- **Sementes:** 5 sementes (0 a 4). A semente muda a inicialização, a ordem dos lotes e o augmentation. A divisão dos dados é fixa.
- **Resolução:** uma por dataset no núcleo. **[decidir]**: sintético ?, CIFAR-100 32 px, Fruits-360 96 px.
  - O sintético hoje usa 256 px, 30 épocas e uma única semente, e precisa ser alinhado ao restante.
- **Checkpoint analisado:** o da **última época**, para que todas as redes estejam no mesmo ponto do treino.
- **Arquivos por rede:** `config.json`, `history.json`, `test_metrics.json` e os pesos, em `runs/<condição>/semente<k>/`. Os pesos são exportados para `models/`.

## 4. Análises do núcleo

São feitas nos três datasets, nesta ordem.

### 4.1 Desempenho

- Acurácia global e por classe, como média ± desvio-padrão sobre as sementes.
- Matriz de confusão, com foco na linha e na coluna da referência: com quem ela é confundida.
- **Critério de exclusão:** uma rede com acurácia da referência abaixo de **[decidir]** (por exemplo, 0,7) é registrada, mas não entra nas análises.

### 4.2 CKA: quanto a representação muda

Usar `cka/cka.py`.

- **Imagens:** as de **teste da referência**. O conjunto é fixo e idêntico para todas as redes.
- **Medida:** CKA linear debiased, camada a camada (conv1_1 … conv5_3, fc1, fc2), com o mapa de ativação inteiro achatado.
- **Piso de ruído:** o CKA entre as sementes de uma mesma condição (`cka.piso`).
- **Efeito do rival X**, dentro do mesmo mundo (com ou sem "outros"):

  > Δ(X) = CKA médio dentro das condições − CKA médio entre "completa" e "sem X"

  - O p-valor vem do teste de permutação exato (`cka.comparar_condicoes`). Com 5 + 5 redes há 126 divisões possíveis, então o menor p é 1/126 ≈ 0,008.
  - Reportar também o critério conservador: todos os pares entre condições ficam abaixo de todos os pares dentro delas.
- **Efeito de "outros":** Δ entre "completa" e "completa sem outros".
- **Interação:** Δ(X) sem "outros" − Δ(X) com "outros", para cada rival.
- **Regras:**
  - Nunca usar o CKA entre duas condições de remoção ("sem X" contra "sem Y") para medir efeitos: é uma troca (seção 1).
  - Nunca usar o CKA entre mundos diferentes (com e sem "outros") para medir o efeito de um rival.
- **Figura padrão:** Δ por camada, com uma linha por rival e um painel por mundo.

### 4.3 CRAFT: o que muda

Usar `conceitos/craft_xplique.py`.

- **Parâmetros fixos:** a mesma camada **[decidir]** (por exemplo, conv5_3) e o mesmo número de conceitos k **[decidir]** em todos os datasets. O tamanho do recorte é proporcional à resolução.
- **Imagens:** as de teste da referência que a rede classificou corretamente, partindo do mesmo conjunto base em todas as redes.
- **Estabilidade:** só são interpretados os conceitos consistentes entre as sementes, como em `conceitos/craft_sementes.ipynb`.
- **Rotulagem:**
  - cada conceito recebe um rótulo de um vocabulário fixo: *cor*, *forma/contorno*, *textura*, *parte* (cabo, folha) ou *fundo/contexto*;
  - duas pessoas rotulam, **sem saber a condição**;
  - os desacordos são reportados.
- **Medida:** a importância somada de cada rótulo em cada condição, como média sobre as sementes.

### 4.4 Especificidade: o efeito no comportamento

- **Sondas:** classes que nunca entram em nenhum treino, em dois grupos:
  - **parecidas com a referência** (vermelhas e/ou redondas): cereja e romã no Fruits-360; papoula e rosa no CIFAR-100; círculo laranja e pentágono vermelho no sintético;
  - **neutras.**
- **Medida:** a fração de cada grupo classificada como referência, como média ± desvio-padrão sobre as sementes.
- **Linha de base:** o acaso, que é 1 / número de classes da condição. Ela muda quando "outros" é retirado.
- Referência de implementação: `especificidade()` em `cifar100/analises.py`.

## 5. Estatística e relatório

- Todos os números aparecem como média ± desvio-padrão sobre as 5 sementes.
- **Todos** os testes feitos são reportados, inclusive os sem efeito. Não vale escolher depois só as camadas ou condições "boas".
- Os três datasets recebem as mesmas tabelas e figuras, na mesma ordem: 4.1 → 4.2 → 4.3 → 4.4.

## 6. Previsões

As previsões são registradas antes de rodar.

| # | previsão | análise |
|---|---|---|
| P1 | Δ(Rp) ≥ Δ(Rc) > Δ(Rf) > Δ(Rd): quanto mais parecido o rival, mais a referência muda quando ele é removido | 4.2 |
| P2 | Os efeitos se concentram nas camadas finais, e o de Rp é o mais concentrado nelas | 4.2 |
| P3 | Sem "outros", todos os Δ crescem, e o de Rd é o que mais cresce | 4.2 |
| P4 | Efeito de Rc: da completa para "sem Rc", ganham importância os conceitos de *cor*, e perdem os de *forma* e *textura* | 4.3 |
| P5 | Efeito de Rp: da completa para "sem Rp", perdem importância os conceitos de *parte* (cabo) e de *forma/contorno* fino | 4.3 |
| P6 | A especificidade cai da completa para "sem Rc" e da completa com "outros" para a completa sem "outros": mais sondas vermelhas são classificadas como referência | 4.4 |

## 7. Fora do núcleo

Estas análises só são feitas depois que 4.1 a 4.4 estiverem prontas nos três datasets.

- Resolução (32 contra 96 px) e o controle em tons de cinza, no Fruits-360.
- Conflito de pistas de cor, forma e textura.
- Transformações: rotação de matiz, embaralhamento e desfoque.
- Visualização de features e de canais.
- Os resultados preliminares no Fruits-360 (branch `feat/fruits360`) ficam registrados aqui como evidência exploratória:
  - contra o tomate, a rede usa textura;
  - contra o morango, usa forma;
  - contra a pera, usa forma só em 96 px.

## Decisões pendentes

1. A forma do rival próximo no sintético: oval vermelho ou círculo vermelho com entalhe.
2. A resolução e o N de imagens por classe em cada dataset. Detalhes finos como o "pescoço" da pera podem exigir uma resolução maior (no Fruits-360, só apareceram em 96 px).
3. A camada e o k do CRAFT.
4. O limiar de exclusão por acurácia.
5. A composição de "outros" e das sondas no sintético.
6. Revisar o pool de "outros" do Fruits-360 (*Quince*, *Limes*).
