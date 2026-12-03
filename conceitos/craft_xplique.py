"""
Reimplementação da API CRAFT do Xplique (CraftTorch / CraftManagerTorch) sobre o `Craft` do pacote craft-xai.

O Xplique 2.0.3 exige torch<=2.10 e tensorflow<=2.20, o que conflita com o ambiente do projeto; por isso os métodos
usados no tutorial `Concepts_CRAFT(Pytorch).ipynb` foram portados para cá, seguindo o código do Xplique
(https://github.com/deel-ai/xplique/blob/master/xplique/concepts/craft.py):

- CraftX: fit/estimate_importance com estado + plot_concepts_importances, plot_concepts_crops,
  plot_concept_attribution_legend, plot_concept_attribution_map(s) e plot_image_concepts
- CraftManager: uma instância de CraftX por classe, ajustada nas imagens previstas como aquela classe
- DisplayImportancesOrder: GLOBAL | LOCAL

As imagens são tensores pré-processados (N, C, H, W).

Figuras: os métodos que criam uma figura aceitam `filepath` (caminho SEM extensão). A figura é salva em cada formato de
CONFIG_FIGURAS["formatos"] e depois exibida (CONFIG_FIGURAS["mostrar"] = True) ou fechada (False).
"""
import colorsys
from enum import Enum
from pathlib import Path
from math import ceil

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from craft.craft_torch import Craft, _batch_inference, torch_to_numpy

__all__ = ["DisplayImportancesOrder", "CraftX", "CraftManager", "CMAPS_PADRAO", "CONFIG_FIGURAS", "finalizar_figura"]

CONFIG_FIGURAS = {"mostrar": True, "formatos": ("png",), "dpi": 200}


def finalizar_figura(filepath=None, fig=None):
    """Salva a figura (se filepath, sem extensão) em cada formato de CONFIG_FIGURAS e a exibe ou fecha."""
    fig = fig or plt.gcf()
    if filepath is not None:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        for fmt in CONFIG_FIGURAS["formatos"]:
            fig.savefig(f"{filepath}.{fmt}", dpi=CONFIG_FIGURAS["dpi"], bbox_inches="tight")
    if CONFIG_FIGURAS["mostrar"]:
        plt.show()
    else:
        plt.close(fig)


class DisplayImportancesOrder(Enum):
    """GLOBAL: ordena os conceitos pela importância no conjunto todo; LOCAL: pela importância na imagem."""
    GLOBAL = 0
    LOCAL = 1


def _alpha_cmap(cor):
    """Colormap com canal alfa crescente a partir de uma cor (r, g, b) (0-255 ou 0-1) ou do nome de um cmap."""
    if isinstance(cor, str):
        cmap = plt.get_cmap(cor)
    else:
        c = np.array(cor, dtype=float)
        if np.any(c > 1.0):
            c = c / 255.0
        cmax = np.array(colorsys.rgb_to_hls(*c))
        cmax[-1] = 1.0
        cmax = np.clip(np.array(colorsys.hls_to_rgb(*cmax)), 0, 1)
        cmap = LinearSegmentedColormap.from_list("", [c, cmax])
    lista = cmap(np.arange(256))
    lista[:, -1] = np.linspace(0, 0.85, 256)
    return ListedColormap(lista)


CMAPS_PADRAO = [_alpha_cmap(c) for c in [(54, 197, 240), (210, 40, 95), (236, 178, 46),
                                         (15, 157, 88), (84, 25, 85), (55, 35, 235)]]
CMAPS_PADRAO += [_alpha_cmap(c) for c in plt.get_cmap("tab10").colors]


def _show(img, **kwargs):
    """Exibe uma imagem (C,H,W ou H,W,C) normalizada para [0, 1], sem alterar o array original."""
    img = np.array(torch_to_numpy(img), dtype=np.float32, copy=True)
    if img.ndim == 3 and img.shape[0] == 3:
        img = img.transpose(1, 2, 0)
    img -= img.min()
    if img.max() > 0:
        img /= img.max()
    plt.imshow(img, **kwargs)
    plt.axis("off")


def _clip_percentile(x, p):
    return np.clip(x, np.percentile(x, p), np.percentile(x, 100.0 - p))


class CraftX(Craft):
    """Craft (craft-xai) + API do CraftTorch do Xplique: fit/estimate_importance com estado e plots."""

    def __init__(self, *args, cmaps=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cmaps = CMAPS_PADRAO if cmaps is None else [_alpha_cmap(c) for c in cmaps]
        self.importances = None
        self.most_important_concepts = None

    # ------------------------------------------------------------------ ajuste
    def fit(self, inputs, class_id=0):
        """Extrai crops, fatoriza as ativações (NMF) e guarda (crops, U, W) e a classe analisada."""
        crops, crops_u, w = super().fit(inputs)
        self.inputs, self.class_id = inputs, class_id
        self.crops, self.crops_u, self.concept_bank_w = torch_to_numpy(crops), crops_u, w
        self.crops_por_imagem = len(self.crops) // len(inputs)
        return self.crops, crops_u, w

    def crop_origem(self, crop_ids):
        """Índice (nas imagens do fit) da imagem de onde veio cada crop (os crops de uma imagem são contíguos)."""
        return np.asarray(crop_ids) // self.crops_por_imagem

    def transform(self, inputs, activations=None):
        if activations is None and inputs.ndim == 3:       # uma única imagem
            inputs = inputs[None]
        return super().transform(inputs, activations)

    def estimate_importance(self, inputs=None, nb_design=32):
        """Sobol total por conceito. inputs=None -> global (imagens do fit, guardada); senão local."""
        global_ = inputs is None
        if global_:
            inputs = self.inputs
        elif inputs.ndim == 3:
            inputs = inputs[None]
        importances = np.asarray(super().estimate_importance(inputs, self.class_id, nb_design))
        if global_:
            self.importances = importances
            self.most_important_concepts = np.argsort(importances)[::-1]
            if len(self.cmaps) < self.number_of_concepts:
                raise RuntimeError(f"cores insuficientes ({len(self.cmaps)}) para {self.number_of_concepts} conceitos")
        return importances

    def _check_importances(self):
        if self.importances is None:
            raise RuntimeError("rode estimate_importance() (global) antes de plotar")

    def _cmaps_de(self, conceitos):
        """A cor de um conceito é fixa: a da sua posição no ranking global."""
        rank = {c: i for i, c in enumerate(self.most_important_concepts)}
        return [self.cmaps[rank[c]] for c in conceitos]

    def best_crops_ids(self, c_id, n):
        """Índices dos n crops com maior valor do conceito c_id."""
        return np.argsort(self.crops_u[:, c_id])[::-1][:n]

    def _best_crops(self, c_id, n):
        return self.crops[self.best_crops_ids(c_id, n)]

    # ------------------------------------------------------------------ plots
    def plot_concepts_importances(self, importances=None,
                                  display_importance_order=DisplayImportancesOrder.GLOBAL,
                                  nb_most_important_concepts=None, verbose=False):
        """Barras de importância. importances=None -> globais; senão as passadas (ex.: locais)."""
        self._check_importances()
        if importances is None:
            importances = self.importances
        ordem = np.argsort(importances)[::-1]
        if nb_most_important_concepts is None:          # todos, na ordem dos ids
            conceitos = np.arange(len(importances))
        else:                                           # os n mais importantes, em ordem
            conceitos = ordem[:nb_most_important_concepts]
            ordem = conceitos
        cores = [c(1.0) for c in self._cmaps_de(conceitos)]
        plt.bar(range(len(conceitos)), importances[conceitos], color=cores)
        plt.xticks(range(len(conceitos)), conceitos)
        tipo = "Global" if display_importance_order == DisplayImportancesOrder.GLOBAL else "Local"
        plt.title(f"{tipo} Concept Importance")
        if verbose:
            for c_id in ordem:
                print(f"Concept {c_id} has an importance value of {importances[c_id]:.2f}")

    def plot_concepts_crops(self, nb_crops=10, nb_most_important_concepts=None, verbose=False, filepath=None):
        """Os nb_crops crops com maior valor de U para cada conceito (do mais ao menos importante).

        Uma figura por conceito; filepath pode usar os campos {rank} (posição no ranking global, de 1) e {conceito}.
        """
        self._check_importances()
        conceitos = self.most_important_concepts[:nb_most_important_concepts]
        for rank, c_id in enumerate(conceitos, 1):
            if verbose:
                print(f"Concept {c_id} has an importance value of {self.importances[c_id]:.2f}")
            plt.figure(figsize=(7, 1.25 * ceil(nb_crops / 5)))
            for i, crop in enumerate(self._best_crops(c_id, nb_crops)):
                plt.subplot(ceil(nb_crops / 5), 5, i + 1)
                _show(crop)
            finalizar_figura(None if filepath is None else str(filepath).format(rank=rank, conceito=c_id))

    def plot_concept_attribution_legend(self, nb_most_important_concepts=6, border_width=None, filepath=None):
        """Melhor crop de cada conceito com uma borda na cor usada nos mapas de atribuição."""
        self._check_importances()
        conceitos = self.most_important_concepts[:nb_most_important_concepts]
        for i, (c_id, cmap) in enumerate(zip(conceitos, self._cmaps_de(conceitos))):
            plt.subplot(1, len(conceitos), i + 1)
            crop = self._best_crops(c_id, 1)[0]
            b = border_width or max(1, crop.shape[-1] // 16)
            mask = np.zeros(crop.shape[1:])
            mask[:b, :] = mask[:, :b] = mask[-b:, :] = mask[:, -b:] = 1.0
            _show(crop)
            _show(mask, cmap=cmap)
            plt.title(f"{c_id}", color=cmap(1.0))
        finalizar_figura(filepath)

    def plot_concept_attribution_map(self, image, most_important_concepts, nb_most_important_concepts=5,
                                     filter_percentile=90, clip_percentile=10, alpha=0.65, **plot_kwargs):
        """Imagem com o mapa de cada conceito sobreposto (só os valores acima do percentil filter_percentile)."""
        conceitos = list(most_important_concepts[:nb_most_important_concepts])
        cmaps = self._cmaps_de(conceitos)
        dsize = tuple(image.shape[1:3])
        _show(image, **plot_kwargs)
        image_u = self.transform(image)[0]                       # (h, w, R)
        for c_id, cmap in list(zip(conceitos, cmaps))[::-1]:   # o mais importante por cima
            heatmap = image_u[:, :, c_id]
            sigma = np.percentile(heatmap.flatten(), filter_percentile)
            heatmap = (heatmap * (heatmap > sigma)).astype(np.float32)
            heatmap = cv2.resize(heatmap[:, :, None], dsize=dsize[::-1], interpolation=cv2.INTER_CUBIC)
            if clip_percentile:
                heatmap = _clip_percentile(heatmap, clip_percentile)
            _show(heatmap, cmap=cmap, alpha=alpha, **plot_kwargs)

    def plot_concept_attribution_maps(self, images, importances=None, nb_most_important_concepts=5,
                                      filter_percentile=90, clip_percentile=10, alpha=0.65,
                                      cols=5, img_size=2.0, filepath=None, filepath_legenda=None, **plot_kwargs):
        """Legenda + mapas de atribuição de conceitos para várias imagens (duas figuras)."""
        self.plot_concept_attribution_legend(nb_most_important_concepts=nb_most_important_concepts,
                                             filepath=filepath_legenda)
        if images.ndim == 3:
            images = images[None]
        ordem = self.most_important_concepts if importances is None else np.argsort(importances)[::-1]
        ordem = ordem[:nb_most_important_concepts]

        margin, spacing = 0.3, 0.3
        rows = ceil(len(images) / cols)
        h, w = images.shape[2:4]
        figw = cols * img_size + (cols - 1) * spacing + 2 * margin
        figh = rows * img_size * h / w + (rows - 1) * spacing + 2 * margin
        fig = plt.figure(figsize=(figw, figh))
        fig.subplots_adjust(left=margin / figw, right=1 - margin / figw, bottom=margin / figh,
                            top=1 - margin / figh, wspace=spacing / img_size, hspace=spacing / img_size * w / h)
        for i, img in enumerate(images):
            plt.subplot(rows, cols, i + 1)
            self.plot_concept_attribution_map(img, ordem, nb_most_important_concepts, filter_percentile,
                                              clip_percentile, alpha, **plot_kwargs)
        finalizar_figura(filepath, fig)

    def plot_image_concepts(self, img, display_importance_order=DisplayImportancesOrder.GLOBAL,
                            nb_most_important_concepts=5, filter_percentile=90, clip_percentile=10,
                            alpha=0.65, filepath=None, importances=None, verbose=True, **plot_kwargs):
        """Mapa de atribuição da imagem no centro, melhores crops de cada conceito ao redor e importâncias à direita.

        Com ordem LOCAL, `importances` pode trazer as importâncias locais já calculadas (senão são estimadas).
        """
        self._check_importances()
        if display_importance_order == DisplayImportancesOrder.LOCAL:
            if importances is None:
                importances = self.estimate_importance(inputs=img)
            conceitos = np.argsort(importances)[::-1][:nb_most_important_concepts]
        else:
            importances = self.importances
            conceitos = self.most_important_concepts[:nb_most_important_concepts]

        fig = plt.figure(figsize=(18, 7))
        nb_rows = ceil(len(conceitos) / 2.0)
        gs_main = fig.add_gridspec(nb_rows, 4, hspace=0.4, width_ratios=[0.2, 0.4, 0.2, 0.4])

        fig.add_subplot(gs_main[:, 1])                              # imagem central
        self.plot_concept_attribution_map(img, conceitos, nb_most_important_concepts, filter_percentile,
                                          clip_percentile, alpha, **plot_kwargs)

        gs_conceitos = ([gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=gs_main[i, 0]) for i in range(nb_rows)]
                        + [gridspec.GridSpecFromSubplotSpec(1, 1, subplot_spec=gs_main[i, 2]) for i in range(nb_rows)])
        nb_crops = 6
        for i, (c_id, cmap) in enumerate(zip(conceitos, self._cmaps_de(conceitos))):
            ghost = fig.add_subplot(gs_conceitos[i][:, :])          # moldura colorida ao redor dos crops
            ghost.set_title(f"{c_id}", color=cmap(1.0))
            ghost.axis("off")
            borda = ghost.inset_axes([-0.04, -0.04, 1.08, 1.08])
            borda.set_xticks([]); borda.set_yticks([])
            for spine in borda.spines.values():
                spine.set_edgecolor(cmap(1.0)); spine.set_linewidth(3)
            gs_crops = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_conceitos[i][:, :])
            for j, crop in enumerate(self._best_crops(c_id, nb_crops)):
                fig.add_subplot(gs_crops[j // 3, j % 3])
                _show(crop)

        gs_imp = gridspec.GridSpecFromSubplotSpec(3, 2, width_ratios=[0.1, 0.9], height_ratios=[0.15, 0.6, 0.15],
                                                  subplot_spec=gs_main[:, 3])
        fig.add_subplot(gs_imp[1, 1])
        self.plot_concepts_importances(importances, display_importance_order, nb_most_important_concepts,
                                       verbose=verbose)
        finalizar_figura(filepath, fig)


class CraftManager:
    """Uma instância de CraftX por classe de interesse (API do CraftManagerTorch do Xplique)."""

    def __init__(self, input_to_latent, latent_to_logit, inputs, labels, list_of_class_of_interest=None,
                 number_of_concepts=20, batch_size=64, patch_size=64, device="cuda"):
        self.input_to_latent, self.latent_to_logit = input_to_latent, latent_to_logit
        self.inputs, self.labels = inputs, np.asarray(labels)
        self.batch_size, self.device = batch_size, device
        if list_of_class_of_interest is None:
            list_of_class_of_interest = sorted(set(self.labels.tolist()))
        self.list_of_class_of_interest = list(list_of_class_of_interest)
        self.craft_instances = {c: CraftX(input_to_latent, latent_to_logit, number_of_concepts, batch_size,
                                          patch_size, device) for c in self.list_of_class_of_interest}

    def compute_predictions(self):
        modelo = lambda x: self.latent_to_logit(self.input_to_latent(x))
        logits = _batch_inference(modelo, self.inputs, self.batch_size, device=self.device)
        return torch_to_numpy(logits.argmax(-1))

    def fit(self, nb_samples_per_class=None, verbose=False, fonte="previsao"):
        """Ajusta cada CRAFT nas imagens da sua classe (até nb_samples_per_class).

        fonte="previsao": imagens que o modelo prevê como a classe (como no Xplique);
        fonte="rotulo": imagens cujo rótulo verdadeiro é a classe.
        Os índices (em self.inputs) usados por classe ficam em self.indices.
        """
        if fonte not in ("previsao", "rotulo"):
            raise ValueError(f"fonte deve ser 'previsao' ou 'rotulo', não {fonte!r}")
        self.y_preds = self.compute_predictions()
        ref = self.y_preds if fonte == "previsao" else self.labels
        self.indices = {}
        for c, craft_c in list(self.craft_instances.items()):
            idx_c = np.flatnonzero(ref == c)[:nb_samples_per_class]
            if len(idx_c) == 0:
                print(f"nenhuma imagem prevista como classe {c}: instância removida")
                del self.craft_instances[c]
                continue
            if verbose:
                print(f"Fitting CRAFT instance for class {c} ({len(idx_c)} imagens)")
            craft_c.fit(self.inputs[idx_c], class_id=c)
            self.indices[c] = idx_c

    def estimate_importance(self, nb_design=32, verbose=False):
        for c, craft_c in self.craft_instances.items():
            if verbose:
                print(f"Estimating importances for class {c}")
            craft_c.estimate_importance(nb_design=nb_design)

    def plot_concepts_importances(self, class_id, nb_most_important_concepts=5, verbose=False):
        self.craft_instances[class_id].plot_concepts_importances(
            nb_most_important_concepts=nb_most_important_concepts, verbose=verbose)

    def plot_concepts_crops(self, class_id, nb_crops=10, nb_most_important_concepts=None, verbose=False,
                            filepath=None):
        self.craft_instances[class_id].plot_concepts_crops(nb_crops, nb_most_important_concepts, verbose, filepath)

    def plot_image_concepts(self, img, class_id, display_importance_order=DisplayImportancesOrder.GLOBAL,
                            nb_most_important_concepts=5, filter_percentile=90, clip_percentile=10,
                            alpha=0.65, filepath=None):
        self.craft_instances[class_id].plot_image_concepts(img, display_importance_order, nb_most_important_concepts,
                                                           filter_percentile, clip_percentile, alpha, filepath)
