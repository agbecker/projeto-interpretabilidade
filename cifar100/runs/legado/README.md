# Runs do desenho anterior (legado)

Estas redes foram treinadas antes do `PROTOCOLO.md`. O desenho era outro: a laranja ficava fixa e só o vizinho da maçã era trocado. Por isso, elas **não entram nas análises do protocolo**. Ficam guardadas apenas para registro.

| condição | classes |
|---|---|
| pera | apple · orange · pear · outros |
| pimentao | apple · orange · sweet_pepper · outros |
| nuvem | apple · orange · cloud · outros |
| sem_vizinho | apple · orange · outros |
| pera_sem_outros | apple · orange · pear |

Os hiperparâmetros e o pool de "outros" são os mesmos do desenho atual, e cada condição tem 5 sementes. As configurações e métricas de cada rede estão em `<condição>/semente<k>/`.

Algumas comparações deste desenho são **trocas de vizinho**, como "pera × nuvem". Elas não isolam o efeito de nenhum rival (ver `PROTOCOLO.md`, seção 1).

Entre este desenho e o atual (por adição, ver `PROTOCOLO.md`), houve um desenho por **remoção** ("completa" com os quatro rivais e uma condição sem cada rival). Ele foi implementado, mas nenhuma rede chegou a ser treinada.
