import io, os, re, csv, json, random, zipfile, unicodedata, sys, importlib.util, faulthandler, time, traceback, gc
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
os.chdir(APP_DIR)

# Limita paralelismo nativo para reduzir conflitos entre OpenCV, TensorFlow e PaddlePaddle.
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
try:
    faulthandler.enable(all_threads=True)
except Exception:
    pass

DEBUG_LOG = APP_DIR / "debug_poc_ocr.log"

def debug_log(mensagem):
    """Grava cada etapa em disco; útil porque falha de segmentação encerra o processo sem exceção Python."""
    linha = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {mensagem}"
    print(linha, flush=True)
    try:
        with open(DEBUG_LOG, "a", encoding="utf-8") as log:
            log.write(linha + "\n")
            log.flush()
            os.fsync(log.fileno())
    except Exception:
        pass

import cv2
cv2.setNumThreads(1)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

try:
    import pymupdf as fitz
except ImportError:
    # Compatibilidade com ambientes antigos; a API moderna é pymupdf.
    import fitz

import numpy as np

import streamlit as st

from PIL import Image, ImageDraw, ImageFont, ImageOps

st.set_page_config(page_title="Restauração regional de documentos", page_icon="📄", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stTabs"] button {font-size: 1rem; font-weight: 600; padding: .8rem 1rem;}
[data-testid="stMetric"] {background: #f5f7fb; border: 1px solid #e4e8f0; padding: 1rem; border-radius: 12px;}
div[data-testid="stImage"] {border-radius: 12px; overflow: hidden;}
section[data-testid="stSidebar"] {background: #f8fafc;}
.small-muted {color:#64748b;font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

st.title("Restauração regional de documentos")

st.caption("Aplicação experimental para comparar três CNNs especializadas com uma CNN multitarefa de pesos compartilhados.")

APP_DIR = Path(__file__).resolve().parent
OUT = APP_DIR / "dataset_dnv_poc"
OUT.mkdir(parents=True, exist_ok=True)

CIDADES = ["CHAPECO", "XANXERE", "XAXIM", "CONCORDIA", "SAO MIGUEL DO OESTE", "PINHALZINHO", "MARAVILHA", "PALMITOS", "SAO CARLOS", "CORONEL FREITAS", "QUILOMBO", "ABELARDO LUZ", "CORDILHEIRA ALTA"]

NOMES = ["ANA CLARA MARTINS", "MIGUEL ALVES DA SILVA", "JULIA FERNANDES COSTA", "PEDRO HENRIQUE SOUZA", "MARIA EDUARDA LIMA", "GABRIEL RIBEIRO", "LAURA CAROLINA ROCHA", "JOAO VITOR PEREIRA", "BEATRIZ GOMES", "LUCAS ANDRADE"]

SOBRENOMES = ["DA SILVA", "DOS SANTOS", "DE SOUZA", "PEREIRA", "MARTINS", "COSTA", "FERREIRA", "RODRIGUES"]

# Coordenadas fixas para o modelo DNV enviado (proporções da página inteira).

# Os valores são posicionados automaticamente; não há controles de coordenadas na interface.

# A saída recebe marca d'água explícita para impedir confusão com documento oficial.

DNV_CAMPOS = {

    "numero_dnv": (0.66, 0.015, 0.91, 0.043), "cartao_sus_rn": (0.58, 0.052, 0.78, 0.077),

    "nome_recem_nascido": (0.12, 0.067, 0.54, 0.087), "data_nascimento": (0.11, 0.105, 0.34, 0.128),

    "hora_nascimento": (0.35, 0.105, 0.44, 0.128), "sexo": (0.46, 0.104, 0.57, 0.128),

    "raca_cor_rn": (0.64, 0.104, 0.81, 0.128), "peso": (0.11, 0.144, 0.22, 0.164),

    "apgar_1": (0.26, 0.144, 0.31, 0.164), "apgar_5": (0.33, 0.144, 0.38, 0.164),

    "comprimento": (0.41, 0.144, 0.49, 0.164), "perimetro_cefalico": (0.52, 0.144, 0.61, 0.164),

    "anomalia_congenita": (0.64, 0.144, 0.81, 0.164), "local_ocorrencia": (0.11, 0.186, 0.32, 0.207),

    "estabelecimento": (0.33, 0.186, 0.81, 0.207), "endereco_ocorrencia": (0.11, 0.222, 0.50, 0.244),

    "numero_endereco_ocorrencia": (0.50, 0.222, 0.57, 0.244), "complemento_ocorrencia": (0.57, 0.222, 0.65, 0.244),

    "cep_ocorrencia": (0.66, 0.222, 0.81, 0.244), "bairro_ocorrencia": (0.11, 0.258, 0.35, 0.281),

    "codigo_bairro_ocorrencia": (0.35, 0.258, 0.39, 0.281), "municipio_ocorrencia": (0.40, 0.258, 0.63, 0.281),

    "codigo_municipio_ocorrencia": (0.63, 0.258, 0.77, 0.281), "uf_ocorrencia": (0.78, 0.258, 0.81, 0.281),

    "nome_mae": (0.11, 0.300, 0.80, 0.326), "cartao_sus_mae": (0.52, 0.326, 0.80, 0.346),

    "cpf_mae": (0.52, 0.346, 0.80, 0.365), "escolaridade_mae": (0.11, 0.372, 0.42, 0.396),

    "serie_escolar_mae": (0.43, 0.372, 0.48, 0.396), "ocupacao_mae": (0.50, 0.372, 0.80, 0.396),

    "data_nascimento_mae": (0.11, 0.414, 0.22, 0.435), "idade_mae": (0.22, 0.414, 0.27, 0.435),

    "naturalidade_mae": (0.28, 0.414, 0.49, 0.435), "situacao_conjugal_mae": (0.50, 0.414, 0.65, 0.435),

    "raca_cor_mae": (0.66, 0.414, 0.80, 0.435), "logradouro_mae": (0.11, 0.454, 0.50, 0.477),

    "numero_residencia_mae": (0.50, 0.454, 0.57, 0.477), "complemento_residencia_mae": (0.57, 0.454, 0.65, 0.477),

    "cep_residencia_mae": (0.66, 0.454, 0.80, 0.477), "bairro_residencia_mae": (0.11, 0.492, 0.34, 0.514),

    "codigo_bairro_residencia_mae": (0.34, 0.492, 0.38, 0.514), "municipio_residencia_mae": (0.39, 0.492, 0.77, 0.514),

    "uf_residencia_mae": (0.78, 0.492, 0.81, 0.514), "nome_pai": (0.11, 0.532, 0.73, 0.555),

    "idade_pai": (0.74, 0.532, 0.80, 0.555), "gestacoes_anteriores": (0.15, 0.602, 0.26, 0.623),

    "partos_vaginais": (0.27, 0.602, 0.38, 0.623), "cesareas_anteriores": (0.39, 0.602, 0.49, 0.623),

    "nascidos_vivos_anteriores": (0.51, 0.602, 0.63, 0.623), "perdas_fetais": (0.65, 0.602, 0.78, 0.623),

    "dum": (0.28, 0.660, 0.34, 0.681), "consultas_pre_natal": (0.35, 0.660, 0.40, 0.681),

    "mes_inicio_pre_natal": (0.41, 0.660, 0.46, 0.681), "tipo_gravidez": (0.47, 0.660, 0.52, 0.681),

    "apresentacao": (0.53, 0.660, 0.58, 0.681), "trabalho_parto_induzido": (0.59, 0.660, 0.64, 0.681),

    "tipo_parto": (0.65, 0.660, 0.69, 0.681), "cesarea_trabalho_parto": (0.70, 0.660, 0.75, 0.681),

    "nascimento_assistido_por": (0.76, 0.660, 0.81, 0.681), "anomalias_observadas": (0.11, 0.708, 0.81, 0.764),

    "data_preenchimento": (0.11, 0.795, 0.20, 0.817), "responsavel_preenchimento": (0.21, 0.795, 0.57, 0.817),

    "funcao_responsavel": (0.58, 0.795, 0.81, 0.817), "tipo_documento": (0.11, 0.838, 0.29, 0.858),

    "numero_documento": (0.30, 0.838, 0.56, 0.858), "orgao_emissor": (0.57, 0.838, 0.81, 0.858),

    "cartorio": (0.11, 0.875, 0.42, 0.897), "codigo_cartorio": (0.43, 0.875, 0.51, 0.897),

    "registro_cartorio": (0.52, 0.875, 0.65, 0.897), "data_registro": (0.66, 0.875, 0.81, 0.897),

    "municipio_cartorio": (0.11, 0.910, 0.77, 0.931), "uf_cartorio": (0.78, 0.910, 0.81, 0.931)

}

NOMES = ["AMOSTRA ANA MARTINS", "AMOSTRA MIGUEL SILVA", "AMOSTRA JULIA COSTA", "AMOSTRA PEDRO SOUZA", "AMOSTRA MARIA LIMA", "AMOSTRA GABRIEL ROCHA"]

SOBRENOMES = ["DA SILVA", "DOS SANTOS", "DE SOUZA", "PEREIRA", "MARTINS", "COSTA", "FERREIRA", "RODRIGUES"]

def ler_imagem_upload(arquivo):

    dados = arquivo.getvalue()

    nome = arquivo.name.lower()

    if nome.endswith(".pdf"):

        doc = fitz.open(stream=dados, filetype="pdf")

        if len(doc) == 0: raise ValueError("O PDF não possui páginas.")

        pix = doc[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)

        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    return Image.open(io.BytesIO(dados)).convert("RGB")

def fonte_pil(tamanho):

    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]:

        if os.path.exists(p): return ImageFont.truetype(p, tamanho)

    return ImageFont.load_default()

def gerar_dados(i, rng):

    nome_mae = rng.choice(NOMES) + " " + rng.choice(SOBRENOMES)

    nome_pai = rng.choice(NOMES) + " " + rng.choice(SOBRENOMES)

    dia, mes, ano = rng.randint(1, 28), rng.randint(1, 12), rng.randint(2018, 2025)

    municipio = rng.choice(CIDADES)

    d = {"numero_dnv": f"99-{i+1:08d}-9", "cartao_sus_rn": f"700 {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}",

    "nome_recem_nascido": rng.choice(NOMES), "data_nascimento": f"{dia:02d}/{mes:02d}/{ano}", "hora_nascimento": f"{rng.randrange(24):02d}:{rng.choice([0,10,20,30,40,50]):02d}",

    "sexo": rng.choice(["F", "M", "IGNORADO"]), "raca_cor_rn": rng.choice(["BRANCA", "PRETA", "PARDA", "INDIGENA"]), "peso": f"{rng.randint(2500,4200)} g",

    "apgar_1": str(rng.randint(6,10)), "apgar_5": str(rng.randint(7,10)), "comprimento": f"{rng.randint(45,54)} cm", "perimetro_cefalico": f"{rng.randint(32,37)} cm",

    "anomalia_congenita": rng.choice(["NAO", "IGNORADO"]), "local_ocorrencia": rng.choice(["HOSPITAL", "DOMICILIO", "OUTRO ESTAB. SAUDE"]),

    "estabelecimento": "HOSPITAL SINTETICO REGIONAL", "endereco_ocorrencia": f"RUA DE TESTE, {rng.randint(10,999)}", "numero_endereco_ocorrencia": str(rng.randint(1,999)),

    "complemento_ocorrencia": "ALA SINTETICA", "cep_ocorrencia": f"89{rng.randint(100,999)}-{rng.randint(100,999)}", "bairro_ocorrencia": "CENTRO", "codigo_bairro_ocorrencia": "0001",

    "municipio_ocorrencia": municipio, "codigo_municipio_ocorrencia": "000000", "uf_ocorrencia": "SC", "nome_mae": nome_mae,

    "cartao_sus_mae": f"700 {rng.randint(1000,9999)} {rng.randint(1000,9999)} {rng.randint(10,99)}", "cpf_mae": f"000.{rng.randint(100,999)}.{rng.randint(100,999)}-00",

    "escolaridade_mae": rng.choice(["FUNDAMENTAL", "MEDIO", "SUPERIOR"]), "serie_escolar_mae": str(rng.randint(1,3)), "ocupacao_mae": rng.choice(["PROFISSIONAL SINTETICA", "COMERCIANTE FICTICIA", "ESTUDANTE"]),

    "data_nascimento_mae": f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(1980,2000)}", "idade_mae": str(rng.randint(18,44)), "naturalidade_mae": municipio+"/SC",

    "situacao_conjugal_mae": rng.choice(["SOLTEIRA", "CASADA", "UNIAO ESTAVEL"]), "raca_cor_mae": rng.choice(["BRANCA", "PRETA", "PARDA"]),

    "logradouro_mae": f"RUA FICTICIA, {rng.randint(10,999)}", "numero_residencia_mae": str(rng.randint(1,999)), "complemento_residencia_mae": "CASA 1", "cep_residencia_mae": f"89{rng.randint(100,999)}-{rng.randint(100,999)}",

    "bairro_residencia_mae": "CENTRO", "codigo_bairro_residencia_mae": "0001", "municipio_residencia_mae": municipio, "uf_residencia_mae": "SC", "nome_pai": nome_pai, "idade_pai": str(rng.randint(18,55)),

    "gestacoes_anteriores": str(rng.randint(0,4)), "partos_vaginais": str(rng.randint(0,3)), "cesareas_anteriores": str(rng.randint(0,2)), "nascidos_vivos_anteriores": str(rng.randint(0,4)), "perdas_fetais": str(rng.randint(0,2)),

    "dum": f"{rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{ano-1}", "consultas_pre_natal": str(rng.randint(4,12)), "mes_inicio_pre_natal": str(rng.randint(1,5)), "tipo_gravidez": rng.choice(["UNICA", "DUPLA"]),

    "apresentacao": rng.choice(["CEFALICA", "PELVICA"]), "trabalho_parto_induzido": rng.choice(["SIM", "NAO"]), "tipo_parto": rng.choice(["VAGINAL", "CESAREO"]), "cesarea_trabalho_parto": rng.choice(["SIM", "NAO", "NAO SE APLICA"]),

    "nascimento_assistido_por": rng.choice(["MEDICO", "ENFERMAGEM/OBSTETRIZ", "PARTEIRA"]), "anomalias_observadas": "SEM ANOMALIAS INFORMADAS - DADO SINTETICO", "data_preenchimento": f"{dia:02d}/{mes:02d}/{ano}",

    "responsavel_preenchimento": "RESPONSAVEL FICTICIO", "funcao_responsavel": "OUTROS - SINTETICO", "tipo_documento": "CNES - DADO FICTICIO", "numero_documento": f"TESTE-{i+1:06d}", "orgao_emissor": "ORGAO FICTICIO",

    "cartorio": "CARTORIO FICTICIO PARA TESTES", "codigo_cartorio": "0000", "registro_cartorio": f"{rng.randint(1,9999):04d}", "data_registro": f"{dia:02d}/{mes:02d}/{ano}", "municipio_cartorio": municipio, "uf_cartorio": "SC"}

    return d

def escrever_campos(modelo, dados):

    """Preenche automaticamente os campos configurados no modelo DNV.

    O texto é centralizado verticalmente na área de cada campo para evitar

    que fique sobre os rótulos impressos. A saída é sempre marcada como sintética.

    """

    img = modelo.convert("RGB").copy()

    w, h = img.size

    draw = ImageDraw.Draw(img)

    for campo, (x0, y0, x1, y1) in DNV_CAMPOS.items():

        valor = str(dados.get(campo, "")).strip()

        if not valor:

            continue

        bx0, by0, bx1, by1 = int(x0*w), int(y0*h), int(x1*w), int(y1*h)

        area_w, area_h = max(8, bx1-bx0), max(8, by1-by0)

        margem_x = max(2, int(w*0.002))

        max_w = max(8, area_w-2*margem_x)

        max_h = max(8, area_h-2)

        # Ajusta a fonte ao espaço disponível, mantendo o texto legível.

        fs = max(6, min(12, int(area_h*0.38)))

        fonte = fonte_pil(fs)

        while fs > 5:

            bb = draw.textbbox((0, 0), valor, font=fonte)

            if bb[2]-bb[0] <= max_w and bb[3]-bb[1] <= max_h:

                break

            fs -= 1

            fonte = fonte_pil(fs)

        bb = draw.textbbox((0, 0), valor, font=fonte)

        text_h = bb[3]-bb[1]

        text_y = by0 + max(1, (area_h-text_h)//2) - bb[1]

        draw.text((bx0+margem_x, text_y), valor, fill=(12, 12, 12), font=fonte)

    # Marca d'água explícita para não confundir amostras com documentos oficiais.

    overlay = Image.new("RGBA", img.size, (255,255,255,0))

    od = ImageDraw.Draw(overlay)

    f = fonte_pil(max(18, int(min(w,h)*0.045)))

    marca = "AMOSTRA SINTETICA - SEM VALIDADE"

    bb = od.textbbox((0,0), marca, font=f)

    largura_marca = bb[2]-bb[0]

    od.text((max(0,(w-largura_marca)//2), int(h*0.48)), marca, font=f, fill=(180,20,20,105), stroke_width=1, stroke_fill=(255,255,255,90))

    overlay = overlay.rotate(28, resample=Image.Resampling.BICUBIC, expand=False)

    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

def degradar(imagem, rng, intensidade=0.5):
    """Simula envelhecimento e danos de digitalização com aparência fotográfica.

    Evita riscos aleatórios grossos, grandes manchas geométricas e ruído extremo.
    Os efeitos são combinados com baixa opacidade e variação espacial suave.
    """
    rgb = np.asarray(imagem.convert("RGB")).astype(np.float32)
    h, w = rgb.shape[:2]
    intensidade = float(np.clip(intensidade, 0.1, 1.0))
    escala = max(1, min(h, w))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = rgb.copy()

    # Papel envelhecido: leve mudança de tom e contraste, sem amarelar em excesso.
    envelhecimento = rng.uniform(0.25, 0.75) * intensidade
    tom_papel = np.array([4.0, 2.2, -2.0], dtype=np.float32)
    out = 248.0 - (248.0 - out) * (1.0 - 0.10 * envelhecimento)
    out += tom_papel[None, None, :] * envelhecimento

    # Iluminação irregular: gradiente quase imperceptível e sombra difusa.
    gx, gy = xx / max(w - 1, 1), yy / max(h - 1, 1)
    grad = (gx - 0.5) * rng.uniform(-7, 7) + (gy - 0.5) * rng.uniform(-6, 6)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    rx, ry = rng.uniform(0.25, 0.65) * w, rng.uniform(0.25, 0.65) * h
    sombra = np.exp(-(((xx - cx) / max(rx, 1)) ** 2 +
                       ((yy - cy) / max(ry, 1)) ** 2) * 2.2)
    grad -= sombra * rng.uniform(1.0, 9.0) * intensidade
    out += grad[..., None]

    # Variações lentas de tonalidade simulam envelhecimento e umidade no papel.
    if rng.random() < 0.75:
        campo_ruido = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
            0, 1, (h, w)
        ).astype(np.float32)
        campo = cv2.GaussianBlur(
            campo_ruido, (0, 0), sigmaX=max(12.0, escala * 0.045)
        )
        campo /= float(np.std(campo) + 1e-6)
        intensidade_campo = campo * rng.uniform(1.0, 4.0) * intensidade
        out += intensidade_campo[..., None] * np.array([1.0, 0.92, 0.78], np.float32)

    # Pequenas manchas difusas, com contorno irregular e transparência baixa.
    for _ in range(rng.randint(2, 7)):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        rx = rng.randint(max(2, w // 160), max(4, w // 45))
        ry = rng.randint(max(2, h // 160), max(4, h // 45))
        ang = rng.uniform(0, 180)
        forma = np.zeros((h, w), np.uint8)
        cv2.ellipse(forma, (cx, cy), (rx, ry), ang, 0, 360, 255, -1, cv2.LINE_AA)
        halo = cv2.GaussianBlur(forma, (0, 0), sigmaX=max(1.5, escala / 260))
        alpha = halo.astype(np.float32) / 255.0
        alpha *= rng.uniform(0.025, 0.11) * intensidade
        cor = np.array([
            rng.uniform(125, 205), rng.uniform(115, 195), rng.uniform(100, 180)
        ], dtype=np.float32)
        out = out * (1 - alpha[..., None]) + cor[None, None, :] * alpha[..., None]

    # Um ou dois vincos finos, com sombra e realce paralelos muito discretos.
    if rng.random() < 0.55:
        for _ in range(rng.randint(1, 2)):
            x1, y1 = rng.randint(0, w), rng.randint(0, h)
            x2 = int(np.clip(x1 + rng.randint(-w // 3, w // 3 + 1), 0, w - 1))
            y2 = int(np.clip(y1 + rng.randint(-h // 3, h // 3 + 1), 0, h - 1))
            sombra_linha = tuple([rng.uniform(175, 215)] * 3)
            luz_linha = tuple([rng.uniform(242, 255)] * 3)
            cv2.line(out, (x1, y1), (x2, y2), sombra_linha, 1, cv2.LINE_AA)
            cv2.line(out, (min(w-1, x1+1), min(h-1, y1+1)),
                     (min(w-1, x2+1), min(h-1, y2+1)), luz_linha, 1, cv2.LINE_AA)

    # Vazamento do verso muito suave e desfocado, sem duplicação de alto contraste.
    if rng.random() < 0.45:
        cinza = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        verso = cv2.flip(cinza, 1)
        dx, dy = rng.randint(-3, 4), rng.randint(-3, 4)
        matriz = np.float32([[1, 0, dx], [0, 1, dy]])
        verso = cv2.warpAffine(verso, matriz, (w, h), borderValue=245)
        verso = cv2.GaussianBlur(verso, (0, 0), sigmaX=rng.uniform(2.0, 4.5))
        alpha = rng.uniform(0.025, 0.075) * intensidade
        out = out * (1 - alpha) + verso[..., None].astype(np.float32) * alpha

    # Desbotamento localizado: baixa opacidade e transição gradual.
    if rng.random() < 0.45:
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        rx, ry = rng.uniform(0.04, 0.15) * w, rng.uniform(0.025, 0.10) * h
        area = np.exp(-(((xx - cx) / max(rx, 1)) ** 2 +
                         ((yy - cy) / max(ry, 1)) ** 2) * 1.8)
        fator = area * rng.uniform(0.04, 0.13) * intensidade
        out = out * (1 - fator[..., None]) + 242.0 * fator[..., None]

    # Ruído de scanner quase imperceptível e compressão moderada.
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    out += rng_np.normal(0, rng.uniform(0.5, 2.0) * intensidade, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        qualidade = rng.randint(72, 94)
        ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                                  [cv2.IMWRITE_JPEG_QUALITY, qualidade])
        if ok:
            decodificada = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(decodificada, cv2.COLOR_BGR2RGB)

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def gray(img):
    """Converte imagens PIL ou arrays NumPy para escala de cinza."""
    if img is None:
        raise ValueError("A imagem recebida por gray() é None.")

    # Imagem PIL
    if hasattr(img, "convert"):
        arr = np.array(img.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Imagem NumPy/OpenCV
    arr = np.asarray(img)

    if arr.size == 0:
        raise ValueError("A imagem recebida por gray() está vazia.")

    # Imagem já em escala de cinza
    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            if (
                np.issubdtype(arr.dtype, np.floating)
                and np.nanmax(arr) <= 1.0
            ):
                arr = arr * 255.0

            arr = np.nan_to_num(
                arr, nan=0.0, posinf=255.0, neginf=0.0
            )
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        return arr

    if arr.ndim == 3:
        # Imagem com um único canal
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]

            if arr.dtype != np.uint8:
                if (
                    np.issubdtype(arr.dtype, np.floating)
                    and np.nanmax(arr) <= 1.0
                ):
                    arr = arr * 255.0

                arr = np.nan_to_num(
                    arr, nan=0.0, posinf=255.0, neginf=0.0
                )
                arr = np.clip(arr, 0, 255).astype(np.uint8)

            return arr

        # Imagem BGR ou BGRA
        if arr.shape[2] in (3, 4):
            if arr.dtype != np.uint8:
                if (
                    np.issubdtype(arr.dtype, np.floating)
                    and np.nanmax(arr) <= 1.0
                ):
                    arr = arr * 255.0

                arr = np.nan_to_num(
                    arr, nan=0.0, posinf=255.0, neginf=0.0
                )
                arr = np.clip(arr, 0, 255).astype(np.uint8)

            codigo = (
                cv2.COLOR_BGRA2GRAY
                if arr.shape[2] == 4
                else cv2.COLOR_BGR2GRAY
            )

            return cv2.cvtColor(arr, codigo)

    raise ValueError(
        f"Formato de imagem não suportado por gray(): shape={arr.shape}"
    )


@st.cache_resource(show_spinner=False)
def carregar_rapidocr():
    """Carrega RapidOCR/ONNX Runtime com reconhecimento multilíngue em português."""
    from rapidocr import RapidOCR, EngineType, ModelType, OCRVersion

    # RapidOCR 3.x exige Enum em model_type/ocr_version/engine_type.
    # PP-OCRv6 small inclui português (pt) e outros idiomas latinos.
    params = {
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.model_type": ModelType.SMALL,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.lang_type": "pt",
        "Rec.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.limit_side_len": 1280,
        "Det.limit_type": "max",
        "Det.thresh": 0.30,
        "Det.box_thresh": 0.55,
        "Det.unclip_ratio": 1.5,
    }
    engine = RapidOCR(params=params)
    debug_log("RAPIDOCR: PP-OCRv6 small/PT carregado com ONNX Runtime")
    return engine


def ocr_detalhado(img):
    """Retorna texto, confiança média e caixas de texto usando RapidOCR."""
    try:
        engine = carregar_rapidocr()
        arr = gray(img)
        entrada = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR) if arr.ndim == 2 else arr
        resultado = engine(entrada)

        if resultado is None:
            return "", 0.0, [], ""
        if isinstance(resultado, tuple) and resultado:
            resultado = resultado[0]

        textos_brutos = getattr(resultado, "txts", None)
        confiancas_brutas = getattr(resultado, "scores", None)
        textos = list(textos_brutos) if textos_brutos is not None else []
        confiancas = list(confiancas_brutas) if confiancas_brutas is not None else []
        caixas = getattr(resultado, "boxes", None)
        caixas = list(caixas) if caixas is not None else []

        texto = " ".join(str(t).strip() for t in textos if str(t).strip())
        valores_conf = []
        for valor in confiancas:
            try:
                valores_conf.append(float(valor))
            except (TypeError, ValueError):
                continue
        confianca = float(np.mean(valores_conf) * 100.0) if valores_conf else 0.0

        caixas_saida = []
        for i, caixa in enumerate(caixas):
            try:
                pontos = np.asarray(caixa, dtype=float).reshape(-1, 2)
                if len(pontos) < 4:
                    continue
                x0 = int(max(0, np.floor(np.min(pontos[:, 0]))))
                y0 = int(max(0, np.floor(np.min(pontos[:, 1]))))
                x1 = int(np.ceil(np.max(pontos[:, 0])))
                y1 = int(np.ceil(np.max(pontos[:, 1])))
                txt = str(textos[i]) if i < len(textos) else ""
                conf = float(confiancas[i]) if i < len(confiancas) else 0.0
                caixas_saida.append((x0, y0, x1, y1, txt, conf))
            except (TypeError, ValueError, IndexError):
                continue

        return texto, confianca, caixas_saida, ""
    except ImportError as e:
        return "", 0.0, [], (
            "RapidOCR não está instalado. Execute no ambiente da aplicação: "
            "python -m pip install rapidocr onnxruntime. " + str(e)
        )
    except Exception as e:
        debug_log(f"RAPIDOCR: falha: {type(e).__name__}: {e}")
        return "", 0.0, [], f"Falha no RapidOCR: {type(e).__name__}: {e}"


def ocr_confianca(img, psm=6):
    """Executa OCR e retorna texto, confiança percentual e eventual aviso."""
    texto, confianca, _, erro = ocr_detalhado(img)
    return texto, confianca, erro


class PaddleOCRCompat:
    """Adapta PaddleOCR 2.x e 3.x para o formato usado pelo restante do app."""
    def __init__(self, modelo, versao):
        self.modelo = modelo
        self.versao = versao

    def ocr(self, imagem, cls=True):
        if self.versao == 2:
            try:
                return self.modelo.ocr(imagem, cls=cls)
            except TypeError:
                return self.modelo.ocr(imagem)
        resultados = self.modelo.predict(imagem)
        linhas = []
        for resultado in resultados or []:
            dados = resultado.json if hasattr(resultado, "json") else resultado
            if callable(dados):
                dados = dados()
            if isinstance(dados, dict) and isinstance(dados.get("res"), dict):
                dados = dados["res"]
            if not isinstance(dados, dict):
                continue
            textos = dados.get("rec_texts")
            confiancas = dados.get("rec_scores")
            caixas = dados.get("rec_polys")
            if caixas is None:
                caixas = dados.get("dt_polys")
            textos = [] if textos is None else list(textos)
            confiancas = [] if confiancas is None else list(confiancas)
            caixas = [] if caixas is None else list(caixas)
            for i, texto in enumerate(textos):
                if i >= len(caixas):
                    continue
                try:
                    caixa = np.asarray(caixas[i]).astype(float).tolist()
                    confianca = float(confiancas[i]) if i < len(confiancas) else 0.0
                    linhas.append([caixa, (str(texto), confianca)])
                except (TypeError, ValueError, IndexError):
                    continue
        return [linhas]

@st.cache_resource(show_spinner=False)
def carregar_modelo_ia():
    """Desativa PaddleOCR neste processo para evitar que uma extensão nativa derrube o Streamlit.

    O OCR clássico permanece disponível. Para reativar PaddleOCR, teste-o em um ambiente
    separado e compatível com a versão de Python instalada.
    """
    aviso = (
        "PaddleOCR desativado preventivamente: a importação anterior causou falha de segmentação "
        "em Python 3.13. O OCR e a avaliação CER/WER serão realizados pelo RapidOCR com ONNX Runtime."
    )
    debug_log("PADDLE: importação ignorada preventivamente; usando fallback seguro")
    return None, aviso

def detectar_regioes_com_ia(img, modelo):

    """Usa o detector neural do PaddleOCR para localizar caixas de texto."""

    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    resultado = modelo.ocr(rgb, cls=True)

    caixas = []

    if resultado and resultado[0]:

        h, w = img.shape[:2]

        for item in resultado[0]:

            try:

                pontos, (texto, confianca) = item[0], item[1]

                xs=[int(p[0]) for p in pontos]; ys=[int(p[1]) for p in pontos]

                x0=max(0,min(xs)); y0=max(0,min(ys)); x1=min(w,max(xs)); y1=min(h,max(ys))

                if x1-x0 >= 12 and y1-y0 >= 8:

                    caixas.append({"bbox":(x0,y0,x1,y1),"texto_ia":str(texto),"confianca_ia":float(confianca),"heterogeneidade":heterogeneidade(img[y0:y1,x0:x1])})

            except (TypeError, ValueError, IndexError):

                continue

    # Se o modelo não detectar caixas, o pipeline clássico assume o controle.

    return sorted(caixas,key=lambda r:(r["bbox"][1],r["bbox"][0]))

def extrair_campos_estruturados(imagem, modelo_ia=None):

    """Extrai valores por campo usando caixas do OCR neural e o layout DNV configurado.

    A associação é espacial: cada caixa reconhecida pelo PaddleOCR é atribuída ao

    campo cujo retângulo contém seu centro. Não consulta ground truth/metadados.

    """

    h, w = imagem.shape[:2]

    campos = {nome: {"campo": nome, "valor": "", "confianca_ia": 0.0, "status": "Não localizado"}

              for nome in DNV_CAMPOS}

    if modelo_ia is None:

        return campos, "PaddleOCR não está disponível; a extração estruturada por posição exige a IA. Instale paddlepaddle e paddleocr."

    rgb = cv2.cvtColor(imagem, cv2.COLOR_GRAY2RGB) if len(imagem.shape) == 2 else cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

    try:

        try:

            resultado = modelo_ia.ocr(rgb, cls=True)

        except TypeError:

            resultado = modelo_ia.ocr(rgb)

        itens = resultado[0] if resultado and resultado[0] else []

        reconhecidos = []

        for item in itens:

            try:

                pontos, (texto, confianca) = item[0], item[1]

                xs = [float(p[0]) for p in pontos]

                ys = [float(p[1]) for p in pontos]

                cx, cy = sum(xs)/len(xs)/w, sum(ys)/len(ys)/h

                reconhecidos.append((cx, cy, str(texto).strip(), float(confianca)))

            except (TypeError, ValueError, IndexError, ZeroDivisionError):

                continue

        for nome, (x0, y0, x1, y1) in DNV_CAMPOS.items():

            candidatos = [(txt, conf) for cx, cy, txt, conf in reconhecidos

                          if x0 <= cx <= x1 and y0 <= cy <= y1 and txt]

            if candidatos:

                # A ordem de leitura vertical e horizontal mantém campos com mais de uma caixa.

                campos[nome] = {"campo": nome, "valor": " ".join(t for t, _ in candidatos),

                                "confianca_ia": round(sum(c for _, c in candidatos)/len(candidatos), 4),

                                "status": "Revisar" if sum(c for _, c in candidatos)/len(candidatos) < 0.80 else "Reconhecido"}

        return campos, ""

    except Exception as e:

        return campos, f"Falha na extração estruturada com PaddleOCR: {e}"

def normalizar_rotulo(texto):

    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")

    return re.sub(r"[^a-z0-9]+", " ", texto.lower()).strip()

def analisar_mapa_rotulos(texto):

    """Formato: chave | rótulo principal; sinônimo 1; sinônimo 2 (uma definição por linha)."""

    definicoes = []

    for linha in texto.splitlines():

        if not linha.strip() or "|" not in linha:

            continue

        chave, rotulos = linha.split("|", 1)

        chave = re.sub(r"[^a-zA-Z0-9_]+", "_", chave.strip()).strip("_")

        aliases = [x.strip() for x in rotulos.split(";") if x.strip()]

        if chave and aliases:

            definicoes.append({"campo": chave, "aliases": aliases})

    return definicoes

def extrair_campos_layout_livre(imagem, modelo_ia, definicoes):

    """Extrai campos de layouts desconhecidos por rótulos e proximidade espacial.

    O PaddleOCR fornece texto, caixas e confiança. A associação rótulo-valor é uma

    heurística geométrica configurável, não um modelo treinado especificamente para KIE.

    """

    campos = {d["campo"]: {"campo": d["campo"], "rotulo_detectado": "", "valor": "",

                            "confianca_ia": 0.0, "status": "Rótulo não localizado"} for d in definicoes}

    if not modelo_ia:

        return campos, "PaddleOCR não disponível. Instale paddlepaddle e paddleocr."

    h, w = imagem.shape[:2]

    rgb = cv2.cvtColor(imagem, cv2.COLOR_GRAY2RGB) if len(imagem.shape) == 2 else cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

    try:

        try:

            resultado = modelo_ia.ocr(rgb, cls=True)

        except TypeError:

            resultado = modelo_ia.ocr(rgb)

        raw = resultado[0] if resultado and resultado[0] else []

        itens = []

        for item in raw:

            try:

                pts, (txt, conf) = item[0], item[1]

                xs = [float(pt[0]) for pt in pts]; ys = [float(pt[1]) for pt in pts]

                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

                txt = str(txt).strip()

                if txt:

                    itens.append({"texto": txt, "conf": float(conf), "x0": x0, "x1": x1,

                                  "y0": y0, "y1": y1, "cx": (x0+x1)/2, "cy": (y0+y1)/2,

                                  "norm": normalizar_rotulo(txt)})

            except (TypeError, ValueError, IndexError):

                continue

        itens.sort(key=lambda z: (z["cy"], z["x0"]))

        usados = set()

        for definicao in definicoes:

            aliases = [normalizar_rotulo(a) for a in definicao["aliases"]]

            rotulo = None

            alias_encontrado = ""

            for i, item in enumerate(itens):

                norm = item["norm"]

                # Aceita rótulo isolado ou rótulo junto de pontuação/valor.

                for alias_original, alias in zip(definicao["aliases"], aliases):

                    if alias and (norm == alias or norm.startswith(alias + " ") or norm.startswith(alias + ":")):

                        rotulo = (i, item); alias_encontrado = alias_original; break

                if rotulo: break

            if not rotulo:

                continue

            idx, r = rotulo

            texto_norm = normalizar_rotulo(r["texto"])

            alias_norm = normalizar_rotulo(alias_encontrado)

            inline_valor = re.sub(r"^\s*" + re.escape(alias_norm) + r"\s*[:：**\-**]?\s*", "", texto_norm).strip()

            # Preserva caracteres do texto original ao separar rótulo e valor inline.

            inline_original = re.sub(r"^\s*" + re.escape(alias_encontrado) + r"\s*[:：**\-**]?\s*", "", r["texto"], flags=re.I).strip()

            if inline_original and normalizar_rotulo(inline_original) != alias_norm:

                valor, conf = inline_original, r["conf"]

            else:

                candidatos = []

                for j, cand in enumerate(itens):

                    if j == idx or j in usados or not cand["texto"]:

                        continue

                    dy = cand["cy"] - r["cy"]

                    # Prioriza valor à direita na mesma linha; depois valor logo abaixo.

                    mesma_linha = abs(dy) <= max(18, (r["y1"]-r["y0"])*1.25)

                    direita = cand["x0"] >= r["x1"] - 2 and mesma_linha

                    abaixo = dy > 0 and dy <= max(80, (r["y1"]-r["y0"])*4) and cand["x0"] < r["x1"] + max(100, w*.15)

                    if direita:

                        score = abs(cand["x0"]-r["x1"])/max(w,1) + abs(dy)/max(h,1)*2

                        candidatos.append((score, j, cand))

                    elif abaixo:

                        score = .25 + abs(cand["x0"]-r["x0"])/max(w,1) + dy/max(h,1)

                        candidatos.append((score, j, cand))

                if candidatos:

                    _, j, cand = min(candidatos, key=lambda z: z[0])

                    valor, conf = cand["texto"], min(r["conf"], cand["conf"])

                    usados.add(j)

                else:

                    valor, conf = "", 0.0

            status = "Não localizado" if not valor else ("Revisar" if conf < .80 else "Reconhecido")

            campos[definicao["campo"]] = {"campo": definicao["campo"], "rotulo_detectado": alias_encontrado,

                "valor": valor, "confianca_ia": round(float(conf), 4), "status": status}

            usados.add(idx)

        return campos, ""

    except Exception as e:

        return campos, f"Falha ao extrair campos por rótulo: {e}"

def restauracoes(img):

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(img)

    fundo = np.maximum(cv2.GaussianBlur(img, (0,0), 25), 1)

    iluminacao = cv2.divide(img, fundo, scale=255)

    denoise = cv2.fastNlMeansDenoising(img, None, 10, 7, 21)

    binaria = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)

    nitidez = cv2.addWeighted(img, 1.5, cv2.GaussianBlur(img, (0,0), 2), -0.5, 0)

    return {"Original": img.copy(), "CLAHE": clahe, "Correção de iluminação": iluminacao, "Redução de ruído": denoise, "Binarização adaptativa": binaria, "Nitidez": nitidez}

def detectar_mascara_degradacao(img):
    """Estima pixels anômalos por iluminação local, manchas e ruído; não é um detector semântico treinado."""
    g = gray(img)
    f = g.astype(np.float32)
    fundo = cv2.GaussianBlur(f, (0, 0), 17)
    residuo = np.abs(f - fundo)
    # Desvios de iluminação em relação ao fundo local.
    iluminacao = np.abs(fundo - cv2.GaussianBlur(fundo, (0, 0), 45))
    # Evita marcar tinta/texto escuro como degradação: usa combinação conservadora.
    escuro = np.clip((190.0 - f) / 100.0, 0, 1)
    anomalia = np.clip((residuo - 9.0) / 42.0, 0, 1) * 0.55 + np.clip((iluminacao - 5.0) / 35.0, 0, 1) * 0.45
    anomalia *= (0.35 + 0.65 * (1.0 - escuro))
    m = np.uint8(np.clip(anomalia * 255, 0, 255))
    m = cv2.GaussianBlur(m, (0, 0), 9)
    return m


def harmonizar_reconstrucao(imagem_original, imagem_processada, forca=None):
    """Harmoniza a página inteira para reduzir emendas e preservar o traço original."""
    original = gray(imagem_original)
    processada = gray(imagem_processada)
    if original.shape != processada.shape:
        processada = cv2.resize(processada, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_CUBIC)
    # A correção de iluminação é calculada globalmente, não por retângulos.
    fundo = cv2.GaussianBlur(processada, (0, 0), max(15, min(processada.shape) / 18))
    fundo = np.maximum(fundo, 1)
    corrigida = cv2.divide(processada, fundo.astype(np.uint8), scale=225)
    corrigida = np.clip(corrigida, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.35, tileGridSize=(8, 8)).apply(corrigida)
    # Mistura suave com a fonte original para não apagar linhas e letras impressas.
    local = detectar_mascara_degradacao(original).astype(np.float32) / 255.0
    local = cv2.GaussianBlur(local, (0, 0), 13)
    peso = np.clip(0.12 + 0.25 * local, 0.12, 0.32)
    resultado = original.astype(np.float32) * (1.0 - peso) + clahe.astype(np.float32) * peso
    # No modo neural, a força controla explicitamente quanto da previsão treinada
    # entra no resultado. Nos demais usos, mantém a mistura conservadora original.
    if forca is None:
        resultado = resultado * 0.72 + processada.astype(np.float32) * 0.28
    else:
        alpha = float(np.clip(forca, 0.0, 1.0))
        resultado = original.astype(np.float32) * (1.0 - alpha) + processada.astype(np.float32) * alpha
    return np.clip(resultado, 0, 255).astype(np.uint8)


def heterogeneidade(img):

    if img.size == 0: return 0.0

    h, w = img.shape

    if h < 30 or w < 30: return 0.0

    bordas = cv2.Canny(img, 50, 150)

    quadrantes = [img[:h//2,:w//2], img[:h//2,w//2:], img[h//2:,:w//2], img[h//2:,w//2:]]

    medias = [float(np.mean(q)) for q in quadrantes if q.size]

    desvios = [float(np.std(q)) for q in quadrantes if q.size]

    return min(1.0, np.std(medias)/255 + np.std(desvios)/255 + np.mean(bordas>0)*0.5)

def segmentar(img, x0, y0, x1, y1, nivel=0, max_nivel=5, min_w=180, min_h=70):

    reg = img[y0:y1, x0:x1]

    w, h = x1-x0, y1-y0

    if w <= 0 or h <= 0: return []

    het = heterogeneidade(reg)

    if nivel >= max_nivel or w <= min_w or h <= min_h or (nivel >= 2 and het < 0.12):

        return [{"bbox":(x0,y0,x1,y1), "heterogeneidade":het}]

    if w >= h:

        perfil = np.mean(reg, axis=0)

        grad = np.abs(np.diff(perfil))

        lo, hi = int(w*0.3), max(int(w*0.7), int(w*0.3)+1)

        pos = int(np.argmax(grad[lo:hi])+lo) if len(grad[lo:hi]) else w//2

        pos = max(1, min(w-1, pos))

        return segmentar(img,x0,y0,x0+pos,y1,nivel+1,max_nivel,min_w,min_h) + segmentar(img,x0+pos,y0,x1,y1,nivel+1,max_nivel,min_w,min_h)

    perfil = np.mean(reg, axis=1)

    grad = np.abs(np.diff(perfil))

    lo, hi = int(h*0.3), max(int(h*0.7), int(h*0.3)+1)

    pos = int(np.argmax(grad[lo:hi])+lo) if len(grad[lo:hi]) else h//2

    pos = max(1, min(h-1, pos))

    return segmentar(img,x0,y0,x1,y0+pos,nivel+1,max_nivel,min_w,min_h) + segmentar(img,x0,y0+pos,x1,y1,nivel+1,max_nivel,min_w,min_h)

def combinar_regiao_suave(base, tratada, x0, y0, x1, y1, largura=7):
    """Combina uma região tratada com a imagem-base, compatibilizando dimensões e canais."""
    debug_log(
        f"BLEND: entrada base_shape={getattr(base, 'shape', None)}, "
        f"tratada_shape={getattr(tratada, 'shape', None)}, "
        f"bbox=({x0},{y0},{x1},{y1}), largura={largura}"
    )
    if base is None or tratada is None:
        debug_log("BLEND: ignorado porque base ou tratada é None")
        return

    h, w = base.shape[:2]
    x0 = max(0, int(x0)); y0 = max(0, int(y0))
    x1 = min(w, int(x1)); y1 = min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        debug_log("BLEND: ignorado por caixa vazia após limitar aos limites da imagem")
        return

    roi_base_original = base[y0:y1, x0:x1]
    roi_base = roi_base_original.astype(np.float32)
    roi_tratada = np.asarray(tratada)
    if roi_tratada.size == 0:
        debug_log("BLEND: região tratada vazia; mantendo original")
        return

    # Uniformiza dimensões espaciais antes de qualquer operação aritmética.
    alvo_w, alvo_h = x1 - x0, y1 - y0
    if roi_tratada.shape[:2] != (alvo_h, alvo_w):
        debug_log(f"BLEND: redimensionando região tratada de {roi_tratada.shape[:2]} para {(alvo_h, alvo_w)}")
        roi_tratada = cv2.resize(roi_tratada, (alvo_w, alvo_h), interpolation=cv2.INTER_LINEAR)

    # A imagem-base pode ser grayscale (H,W), enquanto alguns modelos devolvem (H,W,1).
    # Converte explicitamente para o mesmo formato, evitando broadcast inválido.
    if roi_base.ndim == 2:
        if roi_tratada.ndim == 3:
            if roi_tratada.shape[2] == 1:
                roi_tratada = roi_tratada[:, :, 0]
            elif roi_tratada.shape[2] == 3:
                roi_tratada = cv2.cvtColor(roi_tratada.astype(np.uint8), cv2.COLOR_BGR2GRAY)
            elif roi_tratada.shape[2] == 4:
                roi_tratada = cv2.cvtColor(roi_tratada.astype(np.uint8), cv2.COLOR_BGRA2GRAY)
            else:
                debug_log(f"BLEND: canais inesperados {roi_tratada.shape}; usando primeiro canal")
                roi_tratada = roi_tratada[:, :, 0]
    elif roi_base.ndim == 3:
        canais_base = roi_base.shape[2]
        if roi_tratada.ndim == 2:
            roi_tratada = roi_tratada[:, :, None] if canais_base == 1 else np.repeat(roi_tratada[:, :, None], canais_base, axis=2)
        elif roi_tratada.ndim == 3 and roi_tratada.shape[2] != canais_base:
            if canais_base == 1:
                if roi_tratada.shape[2] >= 3:
                    roi_tratada = cv2.cvtColor(roi_tratada[:, :, :3].astype(np.uint8), cv2.COLOR_BGR2GRAY)[:, :, None]
                else:
                    roi_tratada = roi_tratada[:, :, :1]
            elif roi_tratada.shape[2] == 3 and roi_tratada.shape[2] == 4:
                roi_tratada = roi_tratada[:, :, :3]
            else:
                debug_log(f"BLEND: incompatibilidade de canais base={canais_base}, tratada={roi_tratada.shape[2]}; usando canais disponíveis")
                roi_tratada = roi_tratada[:, :, :canais_base]
                if roi_tratada.shape[2] < canais_base:
                    roi_tratada = np.repeat(roi_tratada[:, :, :1], canais_base, axis=2)

    roi_tratada = roi_tratada.astype(np.float32)
    if roi_tratada.shape != roi_base.shape:
        debug_log(f"BLEND: shapes ainda incompatíveis base={roi_base.shape}, tratada={roi_tratada.shape}; mantendo original")
        return

    m = np.ones((alvo_h, alvo_w), dtype=np.float32)
    borda = max(1, min(int(largura), alvo_w // 3, alvo_h // 3))
    if borda > 1:
        m[:borda, :] = np.linspace(0, 1, borda, dtype=np.float32)[:, None]
        m[-borda:, :] = np.minimum(m[-borda:, :], np.linspace(1, 0, borda, dtype=np.float32)[:, None])
        m[:, :borda] *= np.linspace(0, 1, borda, dtype=np.float32)[None, :]
        m[:, -borda:] *= np.linspace(1, 0, borda, dtype=np.float32)[None, :]
    m = cv2.GaussianBlur(m, (0, 0), max(0.8, borda / 2))
    m = np.clip(m, 0, 1)
    if roi_base.ndim == 3:
        m = m[:, :, None]

    debug_log(f"BLEND: shapes finais base={roi_base.shape}, tratada={roi_tratada.shape}, mascara={m.shape}")
    combinado = np.clip(roi_base * (1 - m) + roi_tratada * m, 0, 255).astype(np.uint8)
    if combinado.shape != roi_base_original.shape:
        debug_log(f"BLEND: resultado com shape inesperado {combinado.shape}; mantendo original")
        return
    base[y0:y1, x0:x1] = combinado
    debug_log("BLEND: combinação concluída")


def segmentar_por_degradacao(img, tamanho=160, max_regioes=180):
    """Segmentação adaptativa por blocos de características visuais de degradação.

    Usa contraste local, iluminação, densidade de bordas e variação para separar áreas
    que podem precisar de tratamentos diferentes. É um método clássico explicável,
    não um classificador neural treinado.
    """
    h,w=img.shape[:2]
    if h == 0 or w == 0:
        return []
    blocos=[]
    for y in range(0,h,tamanho):
        for x in range(0,w,tamanho):
            x1=min(w,x+tamanho); y1=min(h,y+tamanho); roi=img[y:y1,x:x1]
            if roi.size == 0: continue
            media=float(np.mean(roi)); desvio=float(np.std(roi))
            bordas=float(np.mean(cv2.Canny(roi,50,150)>0))
            brilho=float(np.mean(np.abs(roi.astype(np.float32)-cv2.GaussianBlur(roi,(0,0),9).astype(np.float32))))
            # Pontuação de anomalia visual em relação ao fundo claro do documento.
            score=min(1.0, abs(235-media)/255*0.45 + desvio/255*0.25 + bordas*0.2 + brilho/80*0.1)
            blocos.append({"bbox":(x,y,x1,y1),"heterogeneidade":score,"classe_degradacao":("escurecimento/manchas" if media < 165 else "baixo contraste" if desvio < 25 and bordas < 0.06 else "ruído/variação local" if brilho > 12 else "texto/fundo misto")})
    if len(blocos) > max_regioes:
        passo=int(np.ceil(len(blocos)/max_regioes)); blocos=blocos[::passo]
    return blocos


def processar_adaptativo(imagem, max_nivel=5, min_w=180, min_h=70, usar_ia=True):

    debug_log(f"PIPELINE: início; imagem tipo={type(imagem).__name__}, shape={getattr(imagem, 'shape', None)}, usar_ia={usar_ia}")
    original = gray(imagem)
    debug_log(f"PIPELINE: conversão para cinza concluída; shape={original.shape}; dtype={original.dtype}")

    metodo_segmentacao = "segmentação adaptativa clássica"

    aviso_ia = ""

    regioes = []

    modelo_ia = None

    if usar_ia:

        debug_log("PIPELINE: solicitando carregamento do detector regional")
        modelo_ia, aviso_ia = carregar_modelo_ia()
        debug_log(f"PIPELINE: carregamento do detector regional retornou modelo={modelo_ia is not None}; aviso={aviso_ia}")

        if modelo_ia is not None:

            try:

                debug_log("PIPELINE: começando detecção neural de regiões")
                regioes = detectar_regioes_com_ia(original, modelo_ia)
                debug_log(f"PIPELINE: detecção neural concluída; regiões={len(regioes)}")

                if regioes:

                    metodo_segmentacao = "IA CNN — detector neural de degradações"

            except Exception as e:

                aviso_ia = f"Falha no detector de IA; usado fallback clássico: {e}"

                regioes = []

    if not regioes:

        # Evita dividir a página inteira em dezenas/centenas de blocos arbitrários.
        # Quando o detector neural não está disponível, usa divisões recursivas maiores.
        debug_log("PIPELINE: começando segmentação clássica recursiva")
        regioes = segmentar(
            original, 0, 0, original.shape[1], original.shape[0],
            max_nivel=min(int(max_nivel), 4), min_w=max(int(min_w), 220),
            min_h=max(int(min_h), 90)
        )
        regioes = [r for r in regioes if (r["bbox"][2]-r["bbox"][0]) >= 40 and (r["bbox"][3]-r["bbox"][1]) >= 20]
        if not regioes:
            regioes = [{"bbox": (0, 0, original.shape[1], original.shape[0]),
                        "heterogeneidade": heterogeneidade(original)}]
        regioes = sorted(regioes,key=lambda r:(r["bbox"][1],r["bbox"][0]))

        metodo_segmentacao = "segmentação clássica recursiva (fallback; não é segmentador neural)"
        debug_log(f"PIPELINE: segmentação clássica concluída; regiões={len(regioes)}")

    reconstruida = original.copy()

    detalhes = []

    h_img, w_img = original.shape[:2]

    mascara = np.zeros((h_img,w_img),dtype=np.uint8)

    for i,r in enumerate(regioes,1):
        debug_log(f"PIPELINE: região {i}/{len(regioes)} bbox={r.get('bbox')}")

        x0,y0,x1,y1=r["bbox"]

        x0=max(0,min(w_img-1,x0)); x1=max(x0+1,min(w_img,x1))

        y0=max(0,min(h_img-1,y0)); y1=max(y0+1,min(h_img,y1))

        rec=original[y0:y1,x0:x1]

        hipoteses=[]

        hipoteses_restauracao = restauracoes(rec)
        debug_log(f"PIPELINE: região {i}; hipóteses={list(hipoteses_restauracao.keys())}")
        for nome,cand in hipoteses_restauracao.items():

            if modelo_ia is not None and usar_ia:

                try:

                    rgb=cv2.cvtColor(cand,cv2.COLOR_GRAY2RGB)

                    debug_log(f"PIPELINE: região {i}; antes de OCR hipótese={nome}, shape={rgb.shape}")
                    saida=modelo_ia.ocr(rgb,cls=True)
                    debug_log(f"PIPELINE: região {i}; OCR concluído hipótese={nome}")

                    itens=saida[0] if saida and saida[0] else []

                    textos=[str(z[1][0]) for z in itens if len(z)>1]

                    confs=[float(z[1][1]) for z in itens if len(z)>1]

                    texto=" ".join(textos)

                    conf=float(np.mean(confs)*100) if confs else 0.0

                    erro=""

                except Exception as e:

                    texto,conf,erro=ocr_confianca(cand,6)

                    erro=f"PaddleOCR falhou nesta hipótese; RapidOCR usado para avaliação: {e}"

            else:

                texto,conf,erro=ocr_confianca(cand,6)

            hipoteses.append({"metodo":nome,"imagem":cand,"texto":texto,"confianca":conf,"erro":erro})

        melhor=max(hipoteses,key=lambda x:x["confianca"]) if hipoteses else {"metodo":"Original","imagem":rec,"texto":"","confianca":0.0,"erro":""}

        combinar_regiao_suave(reconstruida, melhor["imagem"], x0, y0, x1, y1, largura=7)

        mascara[y0:y1,x0:x1]=255

        detalhes.append({"numero":i,"bbox":(x0,y0,x1,y1),"heterogeneidade":r.get("heterogeneidade",heterogeneidade(rec)),"classe_degradacao":r.get("classe_degradacao","região de texto detectada"),"metodo":melhor["metodo"],"confianca":melhor["confianca"],"texto":melhor["texto"],"hipoteses":hipoteses,"texto_ia":r.get("texto_ia",""),"confianca_ia":r.get("confianca_ia",0.0)})

    # Harmonização global após a fusão regional: reduz diferenças de contraste entre áreas.
    debug_log("PIPELINE: harmonização global para reduzir emendas entre regiões")
    reconstruida = harmonizar_reconstrucao(original, reconstruida)

    # Preserva o documento inteiro: regiões sem caixa de texto continuam como no original.

    debug_log("PIPELINE: começando OCR RapidOCR da imagem original")
    texto_ini,conf_ini,err_ini=ocr_confianca(original)
    debug_log(f"PIPELINE: OCR original concluído; caracteres={len(texto_ini)}, confiança={conf_ini}")

    if modelo_ia is not None and usar_ia:

        try:

            debug_log("PIPELINE: antes de OCR PaddleOCR final")
            saida=modelo_ia.ocr(cv2.cvtColor(reconstruida,cv2.COLOR_GRAY2RGB),cls=True)
            debug_log("PIPELINE: OCR PaddleOCR final concluído")

            itens=saida[0] if saida and saida[0] else []

            texto_fim=" ".join(str(z[1][0]) for z in itens if len(z)>1)

            confs=[float(z[1][1]) for z in itens if len(z)>1]

            conf_fim=float(np.mean(confs)*100) if confs else 0.0

            err_fim=""

        except Exception as e:

            texto_fim,conf_fim,err_fim=ocr_confianca(reconstruida)

            err_fim=f"Falha no OCR final de IA; RapidOCR usado: {e}"

    else:

        texto_fim,conf_fim,err_fim=ocr_confianca(reconstruida)

    mapa=cv2.cvtColor(original,cv2.COLOR_GRAY2RGB)

    for r in detalhes:

        x0,y0,x1,y1=r["bbox"]

        cv2.rectangle(mapa,(x0,y0),(x1,y1),(0,120,255),2)

        cv2.putText(mapa,str(r["numero"]),(x0+5,min(y1-3,y0+22)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,80,255),2)

    debug_log(f"PIPELINE: concluído; método={metodo_segmentacao}; regiões={len(detalhes)}")
    return {"original":original,"reconstruida":reconstruida,"mapa":mapa,"regioes":detalhes,"texto_original":texto_ini,"texto_final":texto_fim,"confianca_original":conf_ini,"confianca_final":conf_fim,"erro":err_ini or err_fim,"metodo_segmentacao":metodo_segmentacao,"aviso_ia":aviso_ia,"ia_ativa":modelo_ia is not None and usar_ia}


# ============================================================
# IA NEURAL DE RESTAURAÇÃO (U-Net com TensorFlow/Keras)
# ============================================================

# Formato Keras: não depende de PyTorch nem de checkpoint .pt.
MODELO_RESTAURACAO = APP_DIR / "modelo_restauracao_unet.keras"


def obter_tensorflow():
    try:
        import tensorflow as tf
        # O TensorFlow seleciona a GPU automaticamente quando existe uma versão
        # compatível com CUDA/cuDNN. O crescimento gradual evita reservar toda a VRAM.
        try:
            dispositivos_gpu = tf.config.list_physical_devices("GPU")
            for dispositivo in dispositivos_gpu:
                try:
                    tf.config.experimental.set_memory_growth(dispositivo, True)
                except RuntimeError:
                    # A configuração pode já estar bloqueada se outro trecho iniciou a GPU.
                    pass
            dispositivo_treino = "GPU: " + ", ".join(d.name for d in dispositivos_gpu) if dispositivos_gpu else "CPU (nenhuma GPU TensorFlow detectada)"
            if not getattr(tf, "_poc_dispositivo_registrado", False):
                debug_log(f"TensorFlow {tf.__version__}; dispositivo de treinamento: {dispositivo_treino}")
                tf._poc_dispositivo_registrado = True
        except Exception as erro_gpu:
            dispositivo_treino = f"CPU/GPU automático (não foi possível consultar dispositivos: {erro_gpu})"
        return tf
    except Exception as e:
        raise RuntimeError(
            "Não foi possível importar TensorFlow no processo atual do Streamlit. "
            f"Interpretador: {sys.executable}. Erro original: {type(e).__name__}: {e}. "
            "Instale uma versão do TensorFlow compatível com seu Python e, para GPU NVIDIA, "
            "com suporte CUDA/cuDNN no mesmo ambiente do Streamlit. Não instale tensorflow-cpu "
            "se a intenção for utilizar a GPU."
        ) from e


def obter_informacoes_dispositivo():
    """Retorna a versão do TensorFlow e os dispositivos realmente reconhecidos por ele."""
    tf = obter_tensorflow()
    gpus = tf.config.list_physical_devices("GPU")
    cpus = tf.config.list_physical_devices("CPU")
    return tf.__version__, [d.name for d in gpus], [d.name for d in cpus]


def criar_unet():
    tf = obter_tensorflow()
    layers = tf.keras.layers

    def bloco(x, filtros):
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
        return x

    entrada = layers.Input(shape=(None, None, 1), name="imagem_degradada")
    a = bloco(entrada, 16)
    b = bloco(layers.MaxPooling2D(pool_size=2)(a), 32)
    c = bloco(layers.MaxPooling2D(pool_size=2)(b), 64)
    m = bloco(layers.MaxPooling2D(pool_size=2)(c), 128)
    z = layers.UpSampling2D(size=2, interpolation="bilinear")(m)
    z = bloco(layers.Concatenate()([z, c]), 64)
    z = layers.UpSampling2D(size=2, interpolation="bilinear")(z)
    z = bloco(layers.Concatenate()([z, b]), 32)
    z = layers.UpSampling2D(size=2, interpolation="bilinear")(z)
    z = bloco(layers.Concatenate()([z, a]), 16)
    saida = layers.Conv2D(1, 1, padding="same", activation="sigmoid", name="imagem_restaurada")(z)
    modelo = tf.keras.Model(entrada, saida, name="unet_restauracao_documentos")
    return modelo


def criar_pares_sinteticos(modelo_limpo, quantidade, intensidade, semente, tamanho=128):
    rng=random.Random(int(semente))
    pares=[]
    for i in range(int(quantidade)):
        limpo=escrever_campos(modelo_limpo, gerar_dados(i,rng)).convert("RGB")
        sujo=degradar(limpo,rng,float(intensidade)).convert("RGB")
        alvo=gray(limpo); entrada=gray(sujo)
        h,w=alvo.shape
        # Amostras de regiões variadas, incluindo partes com texto e fundo.
        for _ in range(3):
            if w>tamanho and h>tamanho:
                x=rng.randint(0,w-tamanho); y=rng.randint(0,h-tamanho)
                a=entrada[y:y+tamanho,x:x+tamanho]; b=alvo[y:y+tamanho,x:x+tamanho]
            else:
                a=cv2.resize(entrada,(tamanho,tamanho)); b=cv2.resize(alvo,(tamanho,tamanho))
            pares.append((a.copy(),b.copy()))
    rng.shuffle(pares)
    return pares


def treinar_unet(pares, epocas=10, taxa=0.0003, progresso=None):
    tf = obter_tensorflow()
    if not pares:
        raise ValueError("Não há pares de treinamento.")
    tf.keras.utils.set_random_seed(42)
    # TensorFlow usa formato NHWC: (lote, altura, largura, canais).
    x=np.stack([p[0] for p in pares]).astype(np.float32)[...,None]/255.0
    y=np.stack([p[1] for p in pares]).astype(np.float32)[...,None]/255.0
    rng=random.Random(42)
    indices=list(range(len(pares)))
    rng.shuffle(indices)
    nval=max(1,int(len(indices)*0.15)) if len(indices)>2 else 0
    val_idx=indices[:nval]
    treino_idx=indices[nval:] if nval else indices
    modelo=criar_unet()
    # A rede aprende diretamente a aproximar a imagem limpa de referência.
    # A perda combina erro de pixels e estrutura para preservar linhas e caracteres.
    def perda_documento(y_true, y_pred):
        mae = tf.reduce_mean(tf.abs(y_true - y_pred))
        ssim = 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
        return 0.7 * mae + 0.3 * ssim

    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=float(taxa)), loss=perda_documento, metrics=["mae"])

    class ProgressoTreino(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if progresso is not None:
                progresso.progress(
                    (epoch+1)/int(epocas),
                    text=f"Treinando U-Net: época {epoch+1}/{epocas}"
                )

    kwargs={"x":x[treino_idx],"y":y[treino_idx],"epochs":int(epocas),"batch_size":2,
            "shuffle":True,"verbose":0,"callbacks":[ProgressoTreino()]}
    if val_idx:
        kwargs["validation_data"]=(x[val_idx],y[val_idx])
    resultado=modelo.fit(**kwargs)
    modelo.save(str(MODELO_RESTAURACAO))
    historico=[]
    for i in range(len(resultado.history.get("loss", []))):
        hist={"época":i+1,"perda_treino":float(resultado.history["loss"][i])}
        vals=resultado.history.get("val_loss", [])
        hist["perda_validação"]=float(vals[i]) if i<len(vals) else None
        historico.append(hist)
    return historico,"CPU (TensorFlow)"



def criar_modelo_comparacao(tipo):
    """Cria arquiteturas comparáveis para restauração; todas recebem cinza [0,1]."""
    tf = obter_tensorflow()
    L = tf.keras.layers
    entrada = L.Input(shape=(None, None, 1), name="imagem_degradada")

    if tipo == "CNN residual":
        x = L.Conv2D(32, 3, padding="same", activation="relu")(entrada)
        for _ in range(6):
            residual = L.Conv2D(32, 3, padding="same", activation="relu")(x)
            residual = L.Conv2D(32, 3, padding="same")(residual)
            x = L.Add()([x, residual])
            x = L.Activation("relu")(x)
        correcao = L.Conv2D(1, 3, padding="same", activation="tanh", name="correcao_residual")(x)
        # Usa camadas Keras nativas em vez de Lambda: evita a inferência de forma
        # ambígua em entradas com altura e largura dinâmicas.
        correcao = L.Rescaling(scale=0.40, name="escala_correcao_residual")(correcao)
        saida = L.Add(name="somar_correcao_a_entrada")([entrada, correcao])
        saida = L.ReLU(max_value=1.0, name="limitar_saida_entre_zero_e_um")(saida)
    elif tipo == "Autoencoder convolucional":
        x = L.Conv2D(16, 3, padding="same", activation="relu")(entrada)
        x = L.MaxPooling2D()(x)
        x = L.Conv2D(32, 3, padding="same", activation="relu")(x)
        x = L.MaxPooling2D()(x)
        x = L.Conv2D(64, 3, padding="same", activation="relu")(x)
        x = L.UpSampling2D(interpolation="bilinear")(x)
        x = L.Conv2D(32, 3, padding="same", activation="relu")(x)
        x = L.UpSampling2D(interpolation="bilinear")(x)
        x = L.Conv2D(16, 3, padding="same", activation="relu")(x)
        saida = L.Conv2D(1, 1, padding="same", activation="sigmoid")(x)
    else:
        raise ValueError(f"Arquitetura desconhecida: {tipo}")
    return tf.keras.Model(entrada, saida, name=tipo.lower().replace(" ", "_"))


def treinar_modelo_comparacao(pares, tipo, epocas, caminho, progresso=None):
    """Treina uma arquitetura em pares degradado/limpo e salva seu próprio arquivo."""
    tf = obter_tensorflow()
    x = np.stack([p[0] for p in pares]).astype(np.float32)[..., None] / 255.0
    y = np.stack([p[1] for p in pares]).astype(np.float32)[..., None] / 255.0
    if len(x) < 2:
        raise ValueError("São necessários ao menos dois pares de treino.")
    indices = np.arange(len(x)); np.random.default_rng(42).shuffle(indices)
    nval = max(1, int(len(indices) * 0.15))
    it, iv = indices[nval:], indices[:nval]
    modelo = criar_modelo_comparacao(tipo)
    def perda(y_true, y_pred):
        mae = tf.reduce_mean(tf.abs(y_true-y_pred))
        # SSIM preserva estrutura; gradiente reforça contornos de letras e linhas do formulário.
        estrutural = 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
        grad_true = tf.image.sobel_edges(y_true)
        grad_pred = tf.image.sobel_edges(y_pred)
        bordas = tf.reduce_mean(tf.abs(grad_true-grad_pred))
        return 0.55 * mae + 0.30 * estrutural + 0.15 * bordas
    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003), loss=perda, metrics=["mae"])
    callbacks=[]
    if progresso is not None:
        class CallbackProgresso(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progresso.progress(0.32 + 0.16*(epoch+1)/int(epocas), text=f"CNN restauradora: época {epoch+1}/{epocas}")
        callbacks.append(CallbackProgresso())
    hist=modelo.fit(x[it], y[it], validation_data=(x[iv], y[iv]), epochs=int(epocas), batch_size=8, shuffle=True, verbose=0, callbacks=callbacks)
    modelo.save(str(caminho))
    return [{"época":i+1,"perda_treino":float(v),"perda_validação":float(hist.history["val_loss"][i])} for i,v in enumerate(hist.history["loss"])], modelo


def criar_modelo_multitarefa(tamanho=128):
    """Uma CNN com extrator compartilhado e três cabeças: restauração, máscara e classe regional."""
    tf = obter_tensorflow()
    L = tf.keras.layers
    entrada = L.Input(shape=(tamanho, tamanho, 1), name="imagem_degradada")

    # Extrator compartilhado de características locais.
    x = L.Conv2D(24, 3, padding="same", activation="relu")(entrada)
    x = L.Conv2D(24, 3, padding="same", activation="relu")(x)
    p1 = L.MaxPooling2D(2)(x)
    x2 = L.Conv2D(32, 3, padding="same", activation="relu")(p1)
    x2 = L.Conv2D(32, 3, padding="same", activation="relu")(x2)
    p2 = L.MaxPooling2D(2)(x2)
    meio = L.Conv2D(48, 3, padding="same", activation="relu")(p2)
    meio = L.Conv2D(48, 3, padding="same", activation="relu")(meio)

    # Cabeça de restauração: prevê a imagem limpa com conexão residual conservadora.
    r = L.UpSampling2D(2, interpolation="bilinear")(meio)
    r = L.Concatenate()([r, x2])
    r = L.Conv2D(32, 3, padding="same", activation="relu")(r)
    r = L.UpSampling2D(2, interpolation="bilinear")(r)
    r = L.Concatenate()([r, x])
    r = L.Conv2D(24, 3, padding="same", activation="relu")(r)
    correcao = L.Conv2D(1, 3, padding="same", activation="tanh")(r)
    correcao = L.Rescaling(scale=0.25)(correcao)
    restaurada = L.ReLU(max_value=1.0, name="restauracao")(L.Add()([entrada, correcao]))

    # Cabeça de detecção: mapa probabilístico de degradação por pixel.
    d = L.UpSampling2D(2, interpolation="bilinear")(meio)
    d = L.Concatenate()([d, x2])
    d = L.Conv2D(32, 3, padding="same", activation="relu")(d)
    d = L.UpSampling2D(2, interpolation="bilinear")(d)
    d = L.Concatenate()([d, x])
    d = L.Conv2D(16, 3, padding="same", activation="relu")(d)
    mascara = L.Conv2D(1, 1, padding="same", activation="sigmoid", name="detector_degradacao")(d)

    # Cabeça de seleção: escolhe uma das quatro famílias de tratamento por patch.
    c = L.GlobalAveragePooling2D()(meio)
    c = L.Dense(32, activation="relu")(c)
    classe = L.Dense(4, activation="softmax", name="seletor_regional")(c)
    return tf.keras.Model(entrada, {"restauracao": restaurada,
                                    "detector_degradacao": mascara,
                                    "seletor_regional": classe}, name="cnn_multitarefa_documentos")


def preparar_amostras_multitarefa(docs, semente=42, tamanho=128, max_por_doc=8):
    """Usa as imagens degradadas do dataset e suas máscaras reais de geração."""
    rng = np.random.default_rng(int(semente))
    xs, yr, ym, yc = [], [], [], []
    mapa_classe = {"iluminacao_contraste": 0, "manchas": 1, "ruido_desfoque": 2, "riscos_linhas": 3}
    for _, dados, limpa, degradada_img in docs:
        base = gray(limpa).astype(np.uint8)
        dirty_full = gray(degradada_img).astype(np.uint8)
        mascara_full = dados.get("mascara_degradacao_array") if isinstance(dados, dict) else None
        if mascara_full is None:
            dirty_full, mascara_full = gerar_degradacao_com_mascara(base, random.Random(int(rng.integers(0, 2**31-1))))
        else:
            mascara_full = np.asarray(mascara_full, dtype=np.uint8)
        h, w = base.shape
        tipos = dados.get("tipos_degradacao", []) if isinstance(dados, dict) else []
        classe = mapa_classe.get(tipos[0], 1) if tipos else 1
        for _ in range(max_por_doc):
            if h >= tamanho and w >= tamanho:
                x0 = int(rng.integers(0, w-tamanho+1)); y0 = int(rng.integers(0, h-tamanho+1))
                clean = base[y0:y0+tamanho, x0:x0+tamanho].copy()
                dirty = dirty_full[y0:y0+tamanho, x0:x0+tamanho].copy()
                mask = mascara_full[y0:y0+tamanho, x0:x0+tamanho].copy()
            else:
                clean = cv2.resize(base, (tamanho, tamanho))
                dirty = cv2.resize(dirty_full, (tamanho, tamanho))
                mask = cv2.resize(mascara_full, (tamanho, tamanho), interpolation=cv2.INTER_NEAREST)
            xs.append(dirty.astype(np.float32)[...,None]/255.0)
            yr.append(clean.astype(np.float32)[...,None]/255.0)
            ym.append(mask.astype(np.float32)[...,None]/255.0)
            yc.append(classe)
    return (np.asarray(xs, np.float32), np.asarray(yr, np.float32),
            np.asarray(ym, np.float32), np.asarray(yc, np.int32))


def treinar_modelo_multitarefa(docs, epocas, caminho, semente=42, progresso=None):
    """Treina as três tarefas conjuntamente com um extrator de características compartilhado."""
    tf = obter_tensorflow()
    x, yr, ym, yc = preparar_amostras_multitarefa(docs, semente=semente)
    if len(x) < 8:
        raise ValueError("Poucas amostras para treinar a CNN multitarefa.")
    ordem = np.random.default_rng(int(semente)).permutation(len(x))
    nv = max(1, int(len(ordem)*0.15)); iv, it = ordem[:nv], ordem[nv:]
    modelo = criar_modelo_multitarefa()
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
        loss={"restauracao": "mae", "detector_degradacao": "binary_crossentropy",
              "seletor_regional": "sparse_categorical_crossentropy"},
        loss_weights={"restauracao": 1.0, "detector_degradacao": 0.35, "seletor_regional": 0.2},
        metrics={"restauracao": ["mae"], "detector_degradacao": [tf.keras.metrics.BinaryAccuracy(name="pixel_accuracy")],
                 "seletor_regional": ["accuracy"]})
    callbacks=[]
    if progresso is not None:
        class Progresso(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progresso.progress((epoch+1)/int(epocas), text=f"CNN multitarefa: época {epoch+1}/{epocas}")
        callbacks.append(Progresso())
    hist = modelo.fit(x[it], {"restauracao":yr[it], "detector_degradacao":ym[it], "seletor_regional":yc[it]},
        validation_data=(x[iv], {"restauracao":yr[iv], "detector_degradacao":ym[iv], "seletor_regional":yc[iv]}),
        epochs=int(epocas), batch_size=8, shuffle=True, verbose=0, callbacks=callbacks)
    modelo.save(str(caminho))
    return modelo, hist.history, (x[iv], yr[iv], ym[iv], yc[iv])


def avaliar_multitarefa_em_documentos(docs, modelo):
    """Avalia restauração sobre documentos não usados no treino, usando métricas já disponíveis."""
    resultados=[]
    for nome, _, limpa, suja in docs:
        original=gray(suja).astype(np.float32)/255.0
        h,w=original.shape
        # Inferência em patches para respeitar a entrada fixa de 128x128.
        saida=np.zeros((h,w),np.float32); peso=np.zeros((h,w),np.float32)
        tam=128; passo=96
        ys=list(range(0,max(1,h-tam+1),passo)); xs=list(range(0,max(1,w-tam+1),passo))
        if not ys or ys[-1] != max(0,h-tam): ys.append(max(0,h-tam))
        if not xs or xs[-1] != max(0,w-tam): xs.append(max(0,w-tam))
        janela=np.maximum(np.outer(np.hanning(tam),np.hanning(tam)),0.05).astype(np.float32)
        for y0 in ys:
            for x0 in xs:
                patch=original[y0:min(y0+tam,h),x0:min(x0+tam,w)]
                ph,pw=patch.shape
                if ph<tam or pw<tam:
                    patch=cv2.copyMakeBorder(patch,0,tam-ph,0,tam-pw,cv2.BORDER_REFLECT_101)
                pred=modelo.predict(patch[None,...,None],verbose=0)["restauracao"][0,:,:,0][:ph,:pw]
                win=janela[:ph,:pw]
                saida[y0:y0+ph,x0:x0+pw]+=pred*win; peso[y0:y0+ph,x0:x0+pw]+=win
        final=np.clip(saida/np.maximum(peso,1e-6)*255,0,255).astype(np.uint8)
        resultados.append({"documento":nome,"metricas":metricas_imagem(gray(limpa),final)})
    return resultados


def restaurar_com_modelo_comparacao(imagem, modelo, tile=256, sobreposicao=48):
    """Inferência em blocos sobrepostos; janela suave elimina emendas entre blocos."""
    img=gray(imagem); h,w=img.shape; passo=tile-sobreposicao
    acc=np.zeros((h,w),np.float32); weights=np.zeros((h,w),np.float32)
    janela=np.maximum(np.outer(np.hanning(tile),np.hanning(tile)),0.03).astype(np.float32)
    def starts(n):
        if n<=tile: return [0]
        v=list(range(0,n-tile+1,passo))
        if v[-1] != n-tile: v.append(n-tile)
        return v
    for y0 in starts(h):
        for x0 in starts(w):
            patch=img[y0:min(y0+tile,h),x0:min(x0+tile,w)]; ph,pw=patch.shape
            if ph<tile or pw<tile:
                patch=cv2.copyMakeBorder(patch,0,tile-ph,0,tile-pw,cv2.BORDER_REFLECT_101)
            pred=modelo.predict(patch.astype(np.float32)[None,...,None]/255.0,verbose=0)[0,:,:,0]
            pred=np.clip(pred[:ph,:pw]*255.0,0,255); win=janela[:ph,:pw]
            acc[y0:y0+ph,x0:x0+pw]+=pred*win; weights[y0:y0+ph,x0:x0+pw]+=win
    return np.clip(acc/np.maximum(weights,1e-6),0,255).astype(np.uint8)

def detectar_regioes_por_diferenca(original, candidata, limiar_minimo=10.0):
    """Estima regiões candidatas comparando a imagem de entrada com a saída neural.

    A máscara é uma estimativa de onde a CNN propõe alterações, não uma verdade
    semântica sobre o tipo de degradação. As caixas são refinadas com morfologia
    e componentes conectados; o resultado é auditável no grafo de transformações.
    """
    base = gray(original).astype(np.uint8)
    pred = gray(candidata).astype(np.uint8)
    if pred.shape != base.shape:
        pred = cv2.resize(pred, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    diferenca = cv2.absdiff(base, pred)
    # Usa um limiar robusto à imagem, sem considerar como região qualquer diferença mínima.
    p = float(np.percentile(diferenca, 82)) if diferenca.size else 0.0
    limiar = max(float(limiar_minimo), min(42.0, p))
    mascara = (diferenca >= limiar).astype(np.uint8) * 255
    k = max(3, int(round(min(base.shape[:2]) / 250)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    mascara = cv2.dilate(mascara, kernel, iterations=1)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(mascara, 8)
    area_minima = max(24, int(base.shape[0] * base.shape[1] * 0.000025))
    regioes = []
    mascara_final = np.zeros_like(mascara)
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < area_minima or w < 4 or h < 4:
            continue
        # Margem ao redor da região para incluir bordas e permitir fusão suave.
        margem = max(3, int(round(min(w, h) * 0.08)))
        x0, y0 = max(0, x-margem), max(0, y-margem)
        x1, y1 = min(base.shape[1], x+w+margem), min(base.shape[0], y+h+margem)
        componente = (rotulos[y:y+h, x:x+w] == i).astype(np.uint8) * 255
        mascara_final[y:y+h, x:x+w] = np.maximum(mascara_final[y:y+h, x:x+w], componente)
        roi_diff = diferenca[y:y+h, x:x+w]
        regioes.append({
            "id": f"regiao_{len(regioes)+1:04d}", "bbox": [x0, y0, x1, y1],
            "area_pixels": area, "diferenca_media": round(float(np.mean(roi_diff)), 3),
            "diferenca_maxima": int(np.max(roi_diff)),
            "classe": "alteração candidata detectada pela diferença entrada/saída da CNN"
        })
    # Se a CNN propôs diferenças, mas nenhuma passou pelo filtro de componentes,
    # mantém uma máscara suave de diferenças fortes para não descartar toda a inferência.
    if not regioes and np.any(mascara):
        ys, xs = np.where(mascara > 0)
        if len(xs):
            x0, x1 = int(xs.min()), int(xs.max())+1
            y0, y1 = int(ys.min()), int(ys.max())+1
            regioes = [{"id": "regiao_0001", "bbox": [x0,y0,x1,y1],
                        "area_pixels": int(len(xs)), "diferenca_media": round(float(np.mean(diferenca[mascara>0])),3),
                        "diferenca_maxima": int(np.max(diferenca[mascara>0])),
                        "classe": "alteração candidata agregada"}]
            mascara_final = mascara.copy()
    return diferenca, mascara_final, regioes, limiar


def compor_restauracao_por_regioes(original, candidata, mascara, regioes):
    """Aplica a previsão neural só nas regiões candidatas e faz fusão sem costuras duras."""
    base = gray(original).astype(np.float32)
    pred = gray(candidata).astype(np.float32)
    if pred.shape != base.shape:
        pred = cv2.resize(pred, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    if mascara is None or not np.any(mascara):
        # Nenhuma diferença significativa: não inventa alterações no documento.
        return base.astype(np.uint8), np.zeros(base.shape, np.uint8)
    alpha = (mascara > 0).astype(np.float32)
    # Dilatação pequena e blur gaussiano para a transição não parecer uma colagem.
    k = max(5, int(round(min(base.shape[:2]) / 100)) | 1)
    alpha = cv2.dilate(alpha, np.ones((3,3), np.uint8), iterations=1)
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    if float(alpha.max()) > 0:
        alpha /= float(alpha.max())
    # Mistura conservadora: a CNN só altera pixels próximos das regiões identificadas.
    saida = np.clip(base * (1.0-alpha) + pred * alpha, 0, 255).astype(np.uint8)
    return saida, (alpha*255).astype(np.uint8)


def criar_grafo_transformacoes(nome_arquivo, nome_modelo, caminho_modelo, original, candidata, regioes, limiar):
    """Registra nós e arestas de proveniência em JSON, sem exigir banco externo."""
    import hashlib
    def sha256_array(arr):
        return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    grafo = {"schema": "poc-restauracao-grafo-v1", "arquivo": nome_arquivo,
             "aviso": "Registro experimental; caixas vêm da inferência do detector neural sobre o documento degradado. A classe e o tratamento são previsões e devem ser revisados.",
             "nodes": [], "edges": []}
    grafo["nodes"].extend([
        {"id":"entrada", "tipo":"imagem", "nome":nome_arquivo, "sha256":sha256_array(original), "dimensoes":list(gray(original).shape)},
        {"id":"modelo", "tipo":"modelo_ia", "nome":nome_modelo, "arquivo":str(caminho_modelo), "operacao":"inferência de restauração"},
        {"id":"comparacao", "tipo":"detector_regional_neural", "limiar":float(limiar), "entrada":"imagem degradada", "saida":"máscara prevista pelo detector neural; não usa máscara de treino na inferência"},
        {"id":"saida", "tipo":"imagem_restaurada", "sha256":sha256_array(candidata), "dimensoes":list(gray(candidata).shape)}
    ])
    grafo["edges"].extend([
        {"source":"entrada", "target":"modelo", "relacao":"entrada_para_inferencia"},
        {"source":"entrada", "target":"comparacao", "relacao":"entrada_degradada_processada_pelo_detector_neural"},
        {"source":"modelo", "target":"comparacao", "relacao":"modelo_de_restauracao_usado_depois_da_localizacao"},
        {"source":"comparacao", "target":"saida", "relacao":"mascara_e_fusao_suave"}
    ])
    for r in regioes:
        rid = r["id"]
        grafo["nodes"].append({"id":rid, "tipo":"regiao_candidata", **r,
                                "tratamento":r.get("tratamento", "previsão CNN com máscara e bordas suavizadas")})
        grafo["edges"].append({"source":"comparacao", "target":rid, "relacao":"localizou_caixa"})
        grafo["edges"].append({"source":rid, "target":"saida", "relacao":"regiao_processada_e_fundida"})
    return grafo


def carregar_modelo_restauracao_disponivel():
    """Carrega exclusivamente a CNN residual salva ao lado deste arquivo."""
    tf = obter_tensorflow()
    caminho = APP_DIR / "modeloPOC.keras"
    if not caminho.exists():
        raise FileNotFoundError(f"CNN não encontrada: {caminho}. Execute o Pipeline completo para treiná-la.")
    return "CNN residual", tf.keras.models.load_model(str(caminho), compile=False), caminho


# Modelos auxiliares treinados com degradações sintéticas e rótulos gerados automaticamente.
MODELO_DETECTOR_DEGRADACOES = APP_DIR / "modelo_detector_degradacoes.keras"
MODELO_SELETOR_TRATAMENTO = APP_DIR / "modelo_seletor_tratamento.keras"
CLASSES_TRATAMENTO = ["iluminacao/contraste", "manchas/fundo", "ruido/desfoque", "riscos/linhas"]


def gerar_degradacao_com_mascara(limpa, rng, retornar_tipos=False):
    """Aplica danos deliberadamente visíveis em documentos e retorna máscaras.

    Cada variante recebe de 2 a 4 efeitos escolhidos aleatoriamente. Os efeitos
    têm intensidade suficiente para serem vistos em tela, mas são limitados a
    regiões plausíveis do papel sempre que possível.
    """
    base = gray(limpa).astype(np.uint8)
    h, w = base.shape
    if min(h, w) < 32:
        raise ValueError("Documento muito pequeno para gerar degradações.")

    out = base.astype(np.float32).copy()
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    escala = min(h, w)

    nomes = (
        "manchas_escuras", "manchas_umidade", "riscos", "borrões_tinta",
        "vincos_dobras", "desbotamento", "vazamento_verso", "desfoque",
        "sujeira_bordas", "ruido_digital"
    )
    tipos = {nome: np.zeros((h, w), np.uint8) for nome in nomes}
    mascara = np.zeros((h, w), np.uint8)

    def registrar(nome, m):
        m = (m > 0).astype(np.uint8) * 255
        tipos[nome][:] = np.maximum(tipos[nome], m)
        mascara[:] = np.maximum(mascara, m)

    def elipse_irregular(cx, cy, rx, ry, ang=0):
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (int(cx), int(cy)), (max(2, int(rx)), max(2, int(ry))),
                    float(ang), 0, 360, 255, -1, cv2.LINE_AA)
        deform = rng_np.normal(0, 1, (h, w)).astype(np.float32)
        deform = cv2.GaussianBlur(deform, (0, 0), max(2, escala * 0.018))
        deform /= float(deform.std() + 1e-6)
        borda = m.astype(np.float32) / 255.0
        return np.clip(borda + deform * 0.12, 0, 1)

    # Garante diversidade: cada imagem recebe 2-4 categorias diferentes.
    categorias = list(nomes)
    rng.shuffle(categorias)
    escolhidos = categorias[:rng.randint(2, 4)]

    if "manchas_escuras" in escolhidos:
        # Manchas escuras irregulares, com centro forte e halo difuso.
        for _ in range(rng.randint(2, 5)):
            cx, cy = rng.randint(0, w), rng.randint(0, h)
            rx, ry = rng.uniform(.025, .085)*w, rng.uniform(.012, .055)*h
            forma = elipse_irregular(cx, cy, rx, ry, rng.uniform(0, 180))
            halo = cv2.GaussianBlur(forma, (0, 0), max(2, escala*.018))
            alpha = np.clip(forma*.48 + halo*.20, 0, .72)
            tom = rng.uniform(35, 105)
            out = out*(1-alpha) + tom*alpha
            registrar("manchas_escuras", (halo > .10).astype(np.uint8)*255)

    if "manchas_umidade" in escolhidos:
        # Mancha amarelada/escura de água, grande e claramente delimitada.
        for _ in range(rng.randint(1, 3)):
            cx, cy = rng.randint(0, w), rng.randint(0, h)
            rx, ry = rng.uniform(.06, .16)*w, rng.uniform(.035, .11)*h
            forma = elipse_irregular(cx, cy, rx, ry, rng.uniform(0, 180))
            halo = cv2.GaussianBlur(forma, (0, 0), max(3, escala*.025))
            alpha = np.clip(forma*.34 + halo*.24, 0, .62)
            cor = rng.uniform(125, 175)
            out = out*(1-alpha) + cor*alpha
            # Anel de borda mais escuro, típico de marca de água.
            anel = np.clip(halo-forma*.72, 0, 1)
            out -= anel*rng.uniform(18, 38)
            registrar("manchas_umidade", (halo > .09).astype(np.uint8)*255)

    if "riscos" in escolhidos:
        # Riscos finos e grossos, escuros, com trajetórias inclinadas/curvas.
        for _ in range(rng.randint(5, 13)):
            x1, y1 = rng.randint(0, w), rng.randint(0, h)
            x2 = int(np.clip(x1+rng.randint(-w//3, w//3+1), 0, w-1))
            y2 = int(np.clip(y1+rng.randint(-h//3, h//3+1), 0, h-1))
            esp = rng.choice([1, 2, 3, 4])
            cv2.line(out, (x1, y1), (x2, y2), rng.uniform(15, 95),
                     int(esp), cv2.LINE_AA)
            m = np.zeros((h, w), np.uint8)
            cv2.line(m, (x1, y1), (x2, y2), 255, int(esp+2), cv2.LINE_AA)
            registrar("riscos", m)

    if "borrões_tinta" in escolhidos:
        # Borrões de tinta: traços largos com acúmulo nas extremidades.
        for _ in range(rng.randint(2, 5)):
            x1, y1 = rng.randint(0, w), rng.randint(0, h)
            x2 = int(np.clip(x1+rng.randint(-w//5, w//5+1), 0, w-1))
            y2 = int(np.clip(y1+rng.randint(-h//5, h//5+1), 0, h-1))
            esp = rng.randint(max(5, escala//100), max(8, escala//35))
            cv2.line(out, (x1, y1), (x2, y2), rng.uniform(20, 90),
                     int(esp), cv2.LINE_AA)
            cv2.circle(out, (x1, y1), max(2, esp//2), rng.uniform(15, 75), -1, cv2.LINE_AA)
            cv2.circle(out, (x2, y2), max(2, esp//3), rng.uniform(15, 75), -1, cv2.LINE_AA)
            m = np.zeros((h, w), np.uint8)
            cv2.line(m, (x1, y1), (x2, y2), 255, int(esp+4), cv2.LINE_AA)
            registrar("borrões_tinta", m)

    if "vincos_dobras" in escolhidos:
        # Dobra com sombra escura e linha de luz paralela.
        for _ in range(rng.randint(1, 3)):
            vertical = rng.random() < .5
            if vertical:
                x0 = rng.randint(int(w*.15), max(int(w*.15)+1, int(w*.85)))
                curva = x0 + (rng.uniform(-.05, .05)*w)*np.sin(yy[:, 0]/max(h, 1)*np.pi*2)
                dist = np.abs(xx-curva[:, None])
            else:
                y0 = rng.randint(int(h*.15), max(int(h*.15)+1, int(h*.85)))
                curva = y0 + (rng.uniform(-.05, .05)*h)*np.sin(xx[0, :]/max(w, 1)*np.pi*2)
                dist = np.abs(yy-curva[None, :])
            sigma = rng.uniform(1.5, 3.5)
            sombra = np.exp(-(dist**2)/(2*sigma**2))
            luz = np.exp(-((dist-3*sigma)**2)/(2*(sigma*1.2)**2))
            out -= sombra*rng.uniform(35, 65)
            out += luz*rng.uniform(12, 25)
            registrar("vincos_dobras", (dist < sigma*6).astype(np.uint8)*255)

    if "desbotamento" in escolhidos:
        # Clareia a tinta escura em áreas localizadas.
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        area = elipse_irregular(cx, cy, rng.uniform(.10,.24)*w,
                                rng.uniform(.04,.13)*h, rng.uniform(0,180))
        tinta = np.clip((190-out)/150, 0, 1)
        alpha = area*tinta*rng.uniform(.55,.82)
        out = out*(1-alpha)+245*alpha
        registrar("desbotamento", (area > .10).astype(np.uint8)*255)

    if "vazamento_verso" in escolhidos:
        # Imita letras do verso atravessando a folha, mas rotula somente os
        # traços efetivamente visíveis, e não uma faixa inteira da página.
        verso = cv2.flip(base, 1)
        M = np.float32([[1, 0, rng.randint(-8, 9)], [0, 1, rng.randint(-8, 9)]])
        verso = cv2.warpAffine(verso, M, (w, h), borderValue=245)
        verso = cv2.GaussianBlur(verso, (0, 0), rng.uniform(1.2, 2.5))
        faixa = np.zeros((h,w), np.float32)
        x0 = rng.randint(0, max(1, int(w*.55)))
        faixa[:, x0:min(w, x0+int(w*.45))] = 1
        faixa_suave = cv2.GaussianBlur(faixa, (0,0), max(2,escala*.012))
        alpha = faixa_suave*rng.uniform(.22,.38)
        out = out*(1-alpha)+verso.astype(np.float32)*alpha
        diferenca = cv2.absdiff(base, verso)
        # Os pixels escuros do verso são a evidência local do vazamento.
        tracos = ((diferenca > 16) & (faixa_suave > .10) & (verso < 220)).astype(np.uint8)*255
        tracos = cv2.dilate(tracos, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)), iterations=1)
        registrar("vazamento_verso", tracos)

    if "desfoque" in escolhidos:
        # Borrão localizado de foco/movimento.
        cx, cy = rng.randint(0,w), rng.randint(0,h)
        area = elipse_irregular(cx, cy, rng.uniform(.10,.22)*w,
                                rng.uniform(.05,.14)*h, rng.uniform(0,180))
        borrada = cv2.GaussianBlur(np.clip(out,0,255).astype(np.uint8),
                                   (0,0), rng.uniform(2.0,3.5)).astype(np.float32)
        alpha = np.clip(area*.95,0,.95)
        out = out*(1-alpha)+borrada*alpha
        registrar("desfoque", (area > .10).astype(np.uint8)*255)

    if "sujeira_bordas" in escolhidos:
        # Sujeira concentrada nas margens, como manuseio e armazenamento.
        largura = max(4, int(escala*rng.uniform(.025,.07)))
        d = np.minimum.reduce([xx, yy, w-1-xx, h-1-yy])
        borda = np.clip(1-d/largura,0,1)
        sujeira = borda*rng.uniform(35,70)
        out -= sujeira
        pontos = np.zeros((h,w),np.uint8)
        for _ in range(rng.randint(20,60)):
            px = rng.choice([rng.randint(0,max(1,largura)),
                             rng.randint(max(0,w-largura),w)])
            py = rng.randint(0,h)
            cv2.circle(pontos,(int(px),int(py)),rng.randint(1,4),255,-1)
        registrar("sujeira_bordas", np.maximum((borda>.08).astype(np.uint8)*255,pontos))

    if "ruido_digital" in escolhidos:
        # Ruído localizado em pequenas áreas. Rotular a página inteira fazia
        # o detector aprender que praticamente todos os pixels eram defeito,
        # produzindo uma máscara global e uma única caixa gigante.
        mascara_ruido = np.zeros((h,w), np.uint8)
        quantidade = rng.randint(3, 7)
        for _ in range(quantidade):
            cx, cy = rng.randint(0,w), rng.randint(0,h)
            rx = rng.randint(max(5,w//35), max(8,w//14))
            ry = rng.randint(max(5,h//35), max(8,h//14))
            cv2.ellipse(mascara_ruido, (cx,cy), (rx,ry),
                        rng.uniform(0,180), 0, 360, 255, -1, cv2.LINE_AA)
        mascara_ruido = cv2.GaussianBlur(mascara_ruido,(0,0),2)
        alpha_ruido = mascara_ruido.astype(np.float32)/255.0
        ruido = rng_np.normal(0,rng.uniform(9,16),(h,w)).astype(np.float32)
        out += ruido*alpha_ruido
        registrar("ruido_digital", (mascara_ruido > 35).astype(np.uint8)*255)

    out = np.clip(out,0,255).astype(np.uint8)
    # Compressão JPEG moderada para simular digitalização/armazenamento.
    if rng.random() < .5:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45,70)])
        if ok:
            out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    if retornar_tipos:
        return out, mascara, tipos
    return out, mascara

def preparar_dados_detector(docs, tamanho=128, max_patches_por_doc=16):
    """Prepara patches com rótulos coerentes e amostragem equilibrada.

    Patches positivos são centrados em pixels realmente degradados e precisam
    conter uma fração mínima de máscara. Patches negativos só são aceitos quando
    a máscara inteira é zero; nunca se apaga artificialmente um rótulo positivo.
    """
    xs, ys = [], []
    rng = np.random.default_rng(73)
    for _, dados, limpa, degradada_doc in docs:
        base = gray(limpa).astype(np.uint8)
        dirty = gray(degradada_doc).astype(np.uint8)
        mascara = dados.get("mascara_degradacao_array") if isinstance(dados, dict) else None
        if mascara is None:
            dirty, mascara = gerar_degradacao_com_mascara(base, random.Random(int(rng.integers(0, 2**31-1))))
        mascara = (np.asarray(mascara, dtype=np.uint8) > 0).astype(np.uint8)
        h, w = dirty.shape
        if mascara.shape != (h, w):
            mascara = cv2.resize(mascara, (w, h), interpolation=cv2.INTER_NEAREST)

        positivos = max(1, int(max_patches_por_doc * 0.65))
        negativos = max(0, max_patches_por_doc - positivos)
        coords = []
        ys_pos, xs_pos = np.where(mascara > 0)

        # Positivos: o centro é escolhido dentro da máscara e o recorte é
        # aceito somente se uma parcela mínima dos pixels estiver degradada.
        if len(xs_pos):
            tentativas = 0
            while sum(1 for item in coords if item[2]) < positivos and tentativas < positivos * 20:
                tentativas += 1
                j = int(rng.integers(0, len(xs_pos)))
                x0 = int(np.clip(xs_pos[j] - tamanho // 2, 0, max(0, w - tamanho)))
                y0 = int(np.clip(ys_pos[j] - tamanho // 2, 0, max(0, h - tamanho)))
                x1, y1 = min(w, x0+tamanho), min(h, y0+tamanho)
                if np.mean(mascara[y0:y1, x0:x1]) >= 0.005:
                    coords.append((x0, y0, True))

        # Negativos: procura áreas realmente limpas. Se não houver área limpa,
        # não inventa exemplos negativos com rótulo incorreto.
        tentativas = 0
        while sum(1 for item in coords if not item[2]) < negativos and tentativas < negativos * 30:
            tentativas += 1
            x0 = int(rng.integers(0, max(1, w-tamanho+1))) if w > tamanho else 0
            y0 = int(rng.integers(0, max(1, h-tamanho+1))) if h > tamanho else 0
            x1, y1 = min(w, x0+tamanho), min(h, y0+tamanho)
            if not np.any(mascara[y0:y1, x0:x1]):
                coords.append((x0, y0, False))

        # Se uma imagem não possuir degradação, todos os recortes são negativos.
        if not len(xs_pos) and not coords:
            coords.append((0, 0, False))

        for x0, y0, positivo in coords:
            x1, y1 = min(w, x0+tamanho), min(h, y0+tamanho)
            px = dirty[y0:y1, x0:x1]
            py = mascara[y0:y1, x0:x1]
            if px.shape != (tamanho, tamanho):
                px = cv2.copyMakeBorder(px, 0, tamanho-px.shape[0], 0, tamanho-px.shape[1], cv2.BORDER_REFLECT_101)
                py = cv2.copyMakeBorder(py, 0, tamanho-py.shape[0], 0, tamanho-py.shape[1], cv2.BORDER_CONSTANT, value=0)
            # Espelhamento horizontal/vertical sincronizado entre imagem e máscara.
            if rng.random() < 0.5:
                px, py = cv2.flip(px, 1), cv2.flip(py, 1)
            if rng.random() < 0.5:
                px, py = cv2.flip(px, 0), cv2.flip(py, 0)
            xs.append(px.astype(np.float32) / 255.0)
            ys.append(py.astype(np.float32))

    if not xs:
        raise ValueError("Não foi possível gerar patches para treinar o detector.")
    return np.asarray(xs, np.float32)[..., None], np.asarray(ys, np.float32)[..., None]


def mascara_protecao_texto(img, usar_ocr=True):
    """Usa caixas detectadas pelo RapidOCR para proteger caracteres durante o tratamento."""
    g = gray(img).astype(np.uint8)
    h, w = g.shape
    protecao = np.zeros((h, w), np.uint8)
    if not usar_ocr:
        return protecao, []

    try:
        _, _, caixas_ocr, erro = ocr_detalhado(g)
        caixas = []
        for x0, y0, x1, y1, texto, confianca in caixas_ocr:
            if not texto.strip() or confianca < 0.15 or x1 <= x0 or y1 <= y0:
                continue
            pad = max(2, int(min(x1 - x0, y1 - y0) * 0.22))
            xa, ya = max(0, x0 - pad), max(0, y0 - pad)
            xb, yb = min(w, x1 + pad), min(h, y1 + pad)
            cv2.rectangle(protecao, (xa, ya), (xb, yb), 255, -1)
            caixas.append((xa, ya, xb, yb, texto, confianca))

        if caixas:
            protecao = cv2.dilate(
                protecao,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                iterations=1
            )
        elif erro:
            debug_log(f"RAPIDOCR proteção texto indisponível: {erro}")
        return protecao, caixas
    except Exception as e:
        debug_log(f"RAPIDOCR proteção texto indisponível: {type(e).__name__}: {e}")
        return protecao, []

def aplicar_tratamento_regional(patch, classe):
    """Tratamentos clássicos disponíveis para o seletor escolher por região."""
    a = gray(patch).astype(np.uint8)
    if classe == 0:  # iluminação / contraste
        fundo = cv2.GaussianBlur(a, (0,0), sigmaX=max(5, min(a.shape)/12))
        normalizada = a.astype(np.float32) / np.maximum(fundo.astype(np.float32), 1.0) * 220.0
        return np.clip(normalizada, 0, 255).astype(np.uint8)
    if classe == 1:  # manchas e fundo irregular
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        realce = clahe.apply(a)
        fundo = cv2.medianBlur(a, 21 if min(a.shape) >= 21 else 3)
        corrigida = np.clip(a.astype(np.float32) - fundo.astype(np.float32) + 225, 0, 255)
        return cv2.addWeighted(realce, 0.55, corrigida.astype(np.uint8), 0.45, 0)
    if classe == 2:  # ruído e desfoque
        return cv2.fastNlMeansDenoising(a, None, h=8, templateWindowSize=7, searchWindowSize=21)
    # riscos / linhas: realce de fundo e suavização conservadora
    med = cv2.medianBlur(a, 5 if min(a.shape) >= 5 else 3)
    return cv2.addWeighted(a, 0.35, med, 0.65, 0)


def criar_amostras_seletor(docs, tamanho=64):
    """Cria exemplos de quatro famílias de degradação com rótulos conhecidos."""
    xs, ys = [], []
    rng = np.random.default_rng(911)
    for _, _, limpa, _ in docs:
        base = gray(limpa)
        h, w = base.shape
        for _ in range(4):
            if h >= tamanho and w >= tamanho:
                x = int(rng.integers(0, w-tamanho+1)); y = int(rng.integers(0, h-tamanho+1))
                patch = base[y:y+tamanho, x:x+tamanho].copy()
            else:
                patch = cv2.resize(base, (tamanho,tamanho))
            # Cada transformação é controlada; o rótulo vem da operação aplicada.
            variantes = [
                np.clip(220 + (patch.astype(np.float32)-220)*0.48,0,255).astype(np.uint8),
                cv2.addWeighted(patch, 0.68, np.full_like(patch, 190), 0.32, 0),
                cv2.GaussianBlur(np.clip(patch.astype(np.float32)+rng.normal(0,12,patch.shape),0,255).astype(np.uint8),(5,5),1.2),
                patch.copy()
            ]
            cv2.line(variantes[3], (2, int(rng.integers(0,tamanho))), (tamanho-3, int(rng.integers(0,tamanho))), 70, 2)
            for classe, var in enumerate(variantes):
                xs.append(var.astype(np.float32)/255.0); ys.append(classe)
    return np.asarray(xs)[...,None], np.asarray(ys, dtype=np.int32)


def criar_modelo_detector_degradacoes(tamanho=128):
    """CNN leve de segmentação: prevê uma máscara de degradação por pixel."""
    tf = obter_tensorflow()
    L = tf.keras.layers
    entrada = L.Input(shape=(tamanho, tamanho, 1), name="imagem_degradada")

    # Codificador compacto para aprender padrões locais sem exigir uma U-Net pesada.
    x1 = L.Conv2D(16, 3, padding="same", activation="relu")(entrada)
    x1 = L.Conv2D(16, 3, padding="same", activation="relu")(x1)
    p1 = L.MaxPooling2D(2)(x1)
    x2 = L.Conv2D(32, 3, padding="same", activation="relu")(p1)
    x2 = L.Conv2D(32, 3, padding="same", activation="relu")(x2)
    p2 = L.MaxPooling2D(2)(x2)
    meio = L.Conv2D(48, 3, padding="same", activation="relu")(p2)
    meio = L.Conv2D(48, 3, padding="same", activation="relu")(meio)

    # Decodificador com conexões de detalhe para recuperar formas e bordas diagonais.
    u2 = L.UpSampling2D(2, interpolation="bilinear")(meio)
    u2 = L.Concatenate()([u2, x2])
    u2 = L.Conv2D(32, 3, padding="same", activation="relu")(u2)
    u1 = L.UpSampling2D(2, interpolation="bilinear")(u2)
    u1 = L.Concatenate()([u1, x1])
    u1 = L.Conv2D(16, 3, padding="same", activation="relu")(u1)
    saida = L.Conv2D(1, 1, padding="same", activation="sigmoid", name="mascara_degradacao")(u1)
    return tf.keras.Model(entrada, saida, name="detector_cnn_degradacoes")


def treinar_modelos_regionais(docs, epocas=10, progresso=None):
    tf = obter_tensorflow()
    xd, yd = preparar_dados_detector(docs, max_patches_por_doc=16)
    detector = criar_modelo_detector_degradacoes()

    # BCE ponderada + Dice: reduz o efeito do grande desequilíbrio entre
    # pixels normais (maioria) e pixels degradados (minoria).
    def perda_bce_dice(y_true, y_pred):
        eps = tf.keras.backend.epsilon()
        positivos = tf.reduce_sum(y_true, axis=[1, 2, 3], keepdims=True)
        negativos = tf.cast(tf.size(y_true), tf.float32) / tf.cast(tf.shape(y_true)[0], tf.float32) - positivos
        peso_pos = tf.clip_by_value(negativos / tf.maximum(positivos, 1.0), 1.0, 20.0)
        bce = -(peso_pos * y_true * tf.math.log(y_pred + eps) + (1.0-y_true) * tf.math.log(1.0-y_pred + eps))
        bce = tf.reduce_mean(bce)
        inter = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
        soma = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3])
        dice = 1.0 - tf.reduce_mean((2.0 * inter + eps) / (soma + eps))
        return 0.6 * bce + 0.4 * dice

    detector.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
                     loss=perda_bce_dice)
    callbacks=[]
    if progresso is not None:
        class ProgressoDetector(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progresso.progress(0.48 + 0.25*(epoch+1)/max(1,int(epocas)), text=f"Detector regional: época {epoch+1}/{epocas}")
        callbacks.append(ProgressoDetector())
    detector.fit(xd, yd, epochs=max(1,int(epocas)), batch_size=8, validation_split=0.1, verbose=0, callbacks=callbacks)
    detector.save(str(MODELO_DETECTOR_DEGRADACOES))
    del xd, yd
    gc.collect()
    tf.keras.backend.clear_session()
    xs, ys = criar_amostras_seletor(docs)
    L = tf.keras.layers
    seletor = tf.keras.Sequential([
        L.Input(shape=(64,64,1)), L.Conv2D(16,3,padding="same",activation="relu"), L.MaxPooling2D(),
        L.Conv2D(24,3,padding="same",activation="relu"), L.MaxPooling2D(),
        L.Conv2D(32,3,padding="same",activation="relu"), L.GlobalAveragePooling2D(),
        L.Dense(24,activation="relu"), L.Dense(4,activation="softmax")
    ], name="seletor_tratamento_regional")
    seletor.compile(optimizer=tf.keras.optimizers.Adam(0.0005), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks2=[]
    if progresso is not None:
        class ProgressoSeletor(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progresso.progress(0.73 + 0.17*(epoch+1)/max(1,int(epocas)), text=f"Seletor regional: época {epoch+1}/{epocas}")
        callbacks2.append(ProgressoSeletor())
    seletor.fit(xs, ys, epochs=max(1,int(epocas)), batch_size=16, validation_split=0.1, verbose=0, callbacks=callbacks2)
    seletor.save(str(MODELO_SELETOR_TRATAMENTO))
    del xs, ys
    gc.collect()
    return detector, seletor

def detectar_com_modelo_neural(original, detector, limiar=0.58, mascara_texto=None):
    img = gray(original)
    h, w = img.shape
    tam = 128  # Deve permanecer igual ao tamanho usado no treinamento do detector.
    passo = 96
    prob = np.zeros((h, w), np.float32)
    pesos = np.zeros((h, w), np.float32)
    janela = np.maximum(np.outer(np.hanning(tam), np.hanning(tam)), 0.05).astype(np.float32)

    def inicios(n):
        if n <= tam:
            return [0]
        v = list(range(0, n - tam + 1, passo))
        if v[-1] != n - tam:
            v.append(n - tam)
        return v

    patches, coords = [], []
    for y in inicios(h):
        for x in inicios(w):
            patch = img[y:min(y + tam, h), x:min(x + tam, w)]
            ph, pw = patch.shape
            if ph < tam or pw < tam:
                patch = cv2.copyMakeBorder(patch, 0, tam - ph, 0, tam - pw, cv2.BORDER_REFLECT_101)
            patches.append(patch.astype(np.float32) / 255.0)
            coords.append((x, y, ph, pw))

    if patches:
        previsoes = detector.predict(np.asarray(patches, dtype=np.float32)[..., None],
                                      batch_size=8, verbose=0)
        for pred, (x, y, ph, pw) in zip(previsoes, coords):
            pred = pred[:ph, :pw, 0]
            win = janela[:ph, :pw]
            prob[y:y + ph, x:x + pw] += pred * win
            pesos[y:y + ph, x:x + pw] += win

    prob /= np.maximum(pesos, 1e-6)
    prob_suave = cv2.GaussianBlur(prob, (0, 0), 0.8)

    # Limiar mais conservador evita que texto impresso, linhas de formulário
    # e variações normais de contraste sejam marcados como defeito.
    limiar_efetivo = float(np.clip(limiar, 0.35, 0.90))
    mascara_binaria = (prob_suave >= limiar_efetivo).astype(np.uint8) * 255

    # Limpa ruído pontual na máscara de pixels.
    kernel_abertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara_binaria = cv2.morphologyEx(mascara_binaria, cv2.MORPH_OPEN, kernel_abertura)

    # Não unir regiões próximas com um fechamento grande: isso fazia manchas,
    # riscos e borrões vizinhos virarem uma única caixa. A abertura remove
    # apenas ruído isolado; os componentes são extraídos da própria máscara.
    mascara_caixas = mascara_binaria.copy()
    kernel_componentes = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mascara_caixas = cv2.morphologyEx(mascara_caixas, cv2.MORPH_OPEN, kernel_componentes)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mascara_caixas, 8)
    regioes = []
    mascara_final = np.zeros_like(mascara_binaria)
    area_min = max(18, int(h * w * 0.000025))

    for i in range(1, n):
        x, y, bw, bh, area = [int(z) for z in stats[i]]
        if area < area_min or bw < 7 or bh < 6:
            continue

        componente = labels[y:y + bh, x:x + bw] == i
        probs_comp = prob_suave[y:y + bh, x:x + bw][componente]
        confianca = float(np.mean(probs_comp)) if probs_comp.size else 0.0
        if confianca < max(limiar_efetivo, 0.52):
            continue

        margem = max(3, int(round(min(bw, bh) * 0.05)))
        x0, y0 = max(0, x - margem), max(0, y - margem)
        x1, y1 = min(w, x + bw + margem), min(h, y + bh + margem)

        # Só os pixels previstos acima do limiar são exibidos como máscara.
        mascara_final[y:y + bh, x:x + bw] = np.maximum(
            mascara_final[y:y + bh, x:x + bw],
            np.where(componente, mascara_binaria[y:y + bh, x:x + bw], 0)
        )
        regioes.append({
            "id": f"regiao_{len(regioes) + 1:04d}",
            "bbox": [x0, y0, x1, y1],
            "area_pixels": int(np.count_nonzero(componente)),
            "probabilidade_media": round(confianca, 4),
            "classe": "região candidata do detector neural"
        })

    # Diagnóstico para a interface e para o relatório: uma fração muito alta
    # indica que o detector ainda está generalizando a máscara para a página.
    detectar_com_modelo_neural.ultimo_diagnostico = {
        "limiar": limiar_efetivo,
        "probabilidade_media": float(np.mean(prob_suave)),
        "probabilidade_maxima": float(np.max(prob_suave)),
        "fracao_pixels_marcados": float(np.mean(mascara_binaria > 0)),
        "componentes_brutos": int(n - 1),
        "regioes_aceitas": int(len(regioes))
    }
    return prob, mascara_final, regioes


def tratar_regioes_com_seletor(original, candidata_cnn, prob_mascara, regioes, seletor):
    base=gray(original).astype(np.float32); cnn=gray(candidata_cnn).astype(np.float32)
    if cnn.shape != base.shape: cnn=cv2.resize(cnn,(base.shape[1],base.shape[0]))
    h,w=base.shape; resultado=base.copy(); alpha_total=np.zeros((h,w),np.float32); resumo=[]
    for r in regioes:
        x0,y0,x1,y1=r["bbox"]; roi=gray(original)[y0:y1,x0:x1]
        if roi.size==0: continue
        patch=cv2.resize(roi,(64,64)).astype(np.float32)[None,...,None]/255.0
        probs=seletor.predict(patch,verbose=0)[0]; classe=int(np.argmax(probs))
        tratamento=aplicar_tratamento_regional(roi,classe).astype(np.float32)
        cnn_roi=cnn[y0:y1,x0:x1]
        # Mistura CNN e tratamento escolhido para região; preserva contexto e suaviza bordas.
        local=0.70*cnn_roi+0.30*tratamento
        mascara_local=(prob_mascara[y0:y1,x0:x1]).astype(np.float32)
        if mascara_local.max()>0: mascara_local/=mascara_local.max()
        mascara_local=cv2.GaussianBlur(mascara_local,(0,0),sigmaX=max(1.0,min(roi.shape)/18))
        mascara_local=np.clip(mascara_local,0,1)*0.90
        atual=resultado[y0:y1,x0:x1]
        resultado[y0:y1,x0:x1]=atual*(1-mascara_local)+local*mascara_local
        alpha_total[y0:y1,x0:x1]=np.maximum(alpha_total[y0:y1,x0:x1],mascara_local)
        r["tratamento_id"]=classe; r["tratamento"]=["correção de iluminação/contraste","correção de manchas/fundo","redução de ruído/desfoque","suavização de riscos/linhas"][classe]
        r["confianca_seletor"]=round(float(probs[classe]),4)
        r["probabilidades_tratamentos"]={CLASSES_TRATAMENTO[j]:round(float(probs[j]),4) for j in range(4)}
        resumo.append({"id":r["id"],"tratamento":r["tratamento"],"confiança":r["confianca_seletor"]})
    # Harmonização global leve para reduzir diferenças entre regiões e fundo.
    saida=np.clip(resultado,0,255).astype(np.uint8)
    saida=cv2.bilateralFilter(saida,5,18,18)
    return saida,(np.clip(alpha_total*255,0,255)).astype(np.uint8),resumo


def renderizar_grafo_inline(grafo):
    """Grafo legível em camadas: nós clicáveis por seleção e metadados na própria página."""
    import html
    import streamlit.components.v1 as components
    nodes=grafo.get("nodes",[]); edges=grafo.get("edges",[])
    if not nodes:
        st.info("Grafo sem nós para exibir."); return
    por_id={str(n.get("id", f"n{i}")):n for i,n in enumerate(nodes)}
    ids=list(por_id); adj={i:[] for i in ids}; indeg={i:0 for i in ids}
    for e in edges:
        a,b=str(e.get("source","")),str(e.get("target",""))
        if a in adj and b in adj:
            adj[a].append(b); indeg[b]+=1
    # Ordenação topológica com tolerância a ciclos; cada nó fica na camada mais próxima da saída.
    fila=[i for i in ids if indeg[i]==0]; nivel={i:0 for i in fila}; processados=[]
    while fila:
        a=fila.pop(0); processados.append(a)
        for b in adj[a]:
            nivel[b]=max(nivel.get(b,0),nivel.get(a,0)+1); indeg[b]-=1
            if indeg[b]==0: fila.append(b)
    for i in ids:
        if i not in nivel: nivel[i]=max(nivel.values(),default=0)+1
    camadas={}
    for i in ids: camadas.setdefault(nivel.get(i,0),[]).append(i)
    largura=max(1000, len(camadas)*250+40); card_w=220; card_h=92; gap_y=26; margem=20
    altura=max(230,max((len(v) for v in camadas.values()),default=1)*(card_h+gap_y)+margem*2)
    pos={}; svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="{altura}" viewBox="0 0 {largura} {altura}">','<rect width="100%" height="100%" fill="#f8fafc"/>']
    for col,(_,grupo) in enumerate(sorted(camadas.items())):
        for ri,ident in enumerate(grupo):
            x=margem+col*250; y=margem+ri*(card_h+gap_y); pos[ident]=(x,y)
    svg.append('<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L6,3 z" fill="#64748b"/></marker></defs>')
    for e in edges:
        a,b=str(e.get("source","")),str(e.get("target",""))
        if a in pos and b in pos:
            x1,y1=pos[a]; x2,y2=pos[b]
            svg.append(f'<path d="M {x1+card_w} {y1+card_h/2} C {x1+card_w+30} {y1+card_h/2}, {x2-30} {y2+card_h/2}, {x2} {y2+card_h/2}" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>')
    for ident,n in por_id.items():
        x,y=pos[ident]; titulo=html.escape(str(n.get("nome",n.get("tipo",ident)))[:31]); tipo=html.escape(str(n.get("tipo","etapa"))[:32]); desc=html.escape(str(n.get("descricao",n.get("tratamento",n.get("relacao",""))))[:48])
        svg.append(f'<rect x="{x}" y="{y}" width="{card_w}" height="{card_h}" rx="12" fill="#e8f1ff" stroke="#3568a8" stroke-width="1.5"/>')
        svg.append(f'<text x="{x+12}" y="{y+23}" font-size="13" font-weight="bold" fill="#17365d">{titulo}</text>')
        svg.append(f'<text x="{x+12}" y="{y+45}" font-size="11" fill="#26384c">{tipo}</text>')
        svg.append(f'<text x="{x+12}" y="{y+66}" font-size="10" fill="#475569">{desc}</text>')
    svg.append('</svg>')
    components.html(''.join(svg), height=min(max(280,altura+12),1000), scrolling=True)
    st.caption("Leia da esquerda para a direita: entrada → OCR/proteção de texto → detector → caixas → seletor/tratamento → fusão/harmonização → saída. As setas refletem as relações registradas no grafo.")
    escolhido=st.selectbox("Clique/seleciona uma etapa para inspecionar os detalhes",ids,key="explorar_grafo_transformacoes")
    st.json(por_id[escolhido])



def metricas_segmentacao(referencia, previsao, limiar=127):
    gt=(np.asarray(referencia)>limiar); pr=(np.asarray(previsao)>0)
    if gt.shape != pr.shape:
        pr=cv2.resize(pr.astype(np.uint8),(gt.shape[1],gt.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    tp=int(np.logical_and(gt,pr).sum()); fp=int(np.logical_and(~gt,pr).sum()); fn=int(np.logical_and(gt,~pr).sum())
    precisao=tp/max(1,tp+fp); revocacao=tp/max(1,tp+fn)
    dice=(2*tp)/max(1,2*tp+fp+fn); iou=tp/max(1,tp+fp+fn)
    return {"Precisão":round(precisao,4),"Recall":round(revocacao,4),"F1/Dice":round(dice,4),"IoU":round(iou,4)}


def tratamento_global_comparacao(imagem):
    """Baseline global: correção de fundo, CLAHE moderado e denoising."""
    a=gray(imagem).astype(np.uint8)
    sigma=max(15.0,min(a.shape)/16.0)
    fundo=cv2.GaussianBlur(a,(0,0),sigmaX=sigma)
    normalizada=cv2.divide(a,np.maximum(fundo,1),scale=225)
    contraste=cv2.createCLAHE(clipLimit=1.8,tileGridSize=(8,8)).apply(normalizada)
    return cv2.fastNlMeansDenoising(contraste,None,7,7,21)

def metricas_imagem(referencia, previsao):
    a=gray(referencia).astype(np.float32); b=gray(previsao).astype(np.float32)
    if a.shape != b.shape: b=cv2.resize(b,(a.shape[1],a.shape[0]))
    mse=float(np.mean((a-b)**2)); psnr=float(99.0 if mse==0 else 20*np.log10(255.0/np.sqrt(mse)))
    try:
        tf=obter_tensorflow()
        ssim=float(tf.reduce_mean(tf.image.ssim(a[None,...,None]/255.0,b[None,...,None]/255.0,max_val=1.0)).numpy())
    except Exception: ssim=float("nan")
    return {"PSNR (dB)":round(psnr,3),"SSIM":round(ssim,4)}

# A aplicação utiliza exclusivamente a CNN residual para restauração.



def executar_ocr_com_ia_ou_fallback(imagem, usar_ia=True):
    """Executa RapidOCR/ONNX Runtime, sem depender de Tesseract ou PaddlePaddle."""
    arr = gray(imagem)
    texto, confianca, erro = ocr_confianca(arr)
    return texto, confianca, ("RapidOCR (ONNX Runtime)" if not erro else erro)



def levenshtein(a,b):

    anterior=list(range(len(b)+1))

    for i,ca in enumerate(a,1):

        atual=[i]

        for j,cb in enumerate(b,1): atual.append(min(atual[-1]+1,anterior[j]+1,anterior[j-1]+(ca!=cb)))

        anterior=atual

    return anterior[-1]

def normalizar(s):

    return re.sub(r"\s+"," ",s.upper()).strip()

def cer(ref, hyp):

    a,b=normalizar(ref),normalizar(hyp)

    return levenshtein(a,b)/max(1,len(a))

def wer(ref, hyp):

    a,b=normalizar(ref).split(),normalizar(hyp).split()

    return levenshtein(a,b)/max(1,len(a))


def extrair_texto_referencia_dataset(dados):
    """Extrai a transcrição de referência dos metadados/JSON associado ao documento."""
    if not isinstance(dados, dict):
        return ""

    # O JSON pode ter sido anexado ao PDF na geração do dataset.
    referencia_json = dados.get("ground_truth_json")
    if isinstance(referencia_json, dict):
        texto_direto = (referencia_json.get("text") or referencia_json.get("texto")
                        or referencia_json.get("transcription") or referencia_json.get("transcricao")
                        or referencia_json.get("full_text") or referencia_json.get("texto_completo"))
        if texto_direto:
            return str(texto_direto).strip()
        dados = {**referencia_json, **dados}

    texto_direto = (dados.get("text") or dados.get("texto") or dados.get("transcription")
                    or dados.get("transcricao") or dados.get("full_text") or dados.get("texto_completo"))
    if texto_direto:
        return str(texto_direto).strip()

    # Alguns datasets guardam os campos em uma lista de objetos.
    campos = dados.get("fields") or dados.get("campos")
    partes = []
    if isinstance(campos, list):
        for campo in campos:
            if not isinstance(campo, dict):
                continue
            valor = campo.get("value", campo.get("valor", campo.get("text", campo.get("transcription", campo.get("transcricao", "")))))
            if valor is not None and not isinstance(valor, (dict, list)):
                valor = str(valor).strip()
                if valor:
                    partes.append(valor)
    elif isinstance(campos, dict):
        for chave, valor in campos.items():
            if valor is not None and not isinstance(valor, (dict, list)):
                valor = str(valor).strip()
                if valor:
                    partes.append(valor)

    # Compatibilidade com os documentos sintéticos: os dados são um dicionário
    # de campos diretamente, sem a estrutura fields/campos.
    if not partes:
        ignorar = {"source_id", "template_id", "source_template", "tipo", "tipo_documento",
                   "bbox", "mascara_degradacao_array", "tipos_degradacao", "amostra_limpa"}
        for chave, valor in dados.items():
            if chave in ignorar or valor is None or isinstance(valor, (dict, list, tuple, np.ndarray)):
                continue
            texto = str(valor).strip()
            if texto:
                partes.append(texto)

    return " ".join(partes)


def avaliar_ocr_documento(imagem, referencia):
    """Executa RapidOCR na página inteira e calcula CER/WER contra a referência."""
    texto, confianca, aviso = ocr_confianca(imagem, 6)
    if not referencia:
        return {"OCR": texto, "CER": None, "WER": None, "Confiança": round(confianca, 2),
                "Aviso": "Documento sem texto de referência nos metadados."}
    if aviso:
        return {"OCR": texto, "CER": None, "WER": None, "Confiança": round(confianca, 2),
                "Aviso": aviso}
    return {"OCR": texto, "CER": round(cer(referencia, texto), 4),
            "WER": round(wer(referencia, texto), 4), "Confiança": round(confianca, 2), "Aviso": ""}


def carregar_referencia_campos_json(arquivo):
    """Lê as anotações JSON do documento e retorna os campos textuais com suas caixas."""
    dados = json.load(arquivo)
    campos = []
    for campo in dados.get("fields", []):
        bbox = campo.get("bbox")
        valor = campo.get("value", "")
        if valor is None or isinstance(valor, (dict, list)):
            continue
        valor = str(valor).strip()
        if not valor or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            x0, y0, x1, y1 = [int(float(v)) for v in bbox]
        except (TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        rotulo = str(campo.get("label") or campo.get("field_id") or f"Campo {len(campos)+1}")
        campos.append({"campo": rotulo, "field_id": str(campo.get("field_id", "")), "referencia": valor,
                       "bbox": [x0, y0, x1, y1]})
    return dados, campos


def avaliar_ocr_por_campos(imagem, campos, largura_base, altura_base):
    """Executa OCR separadamente em cada bbox, escalando as coordenadas para a imagem enviada."""
    h, w = imagem.shape[:2]
    sx = w / max(1.0, float(largura_base))
    sy = h / max(1.0, float(altura_base))
    resultados = []
    for campo in campos:
        x0, y0, x1, y1 = campo["bbox"]
        xa = max(0, min(w, int(round(x0 * sx))))
        xb = max(0, min(w, int(round(x1 * sx))))
        ya = max(0, min(h, int(round(y0 * sy))))
        yb = max(0, min(h, int(round(y1 * sy))))
        recorte = imagem[ya:yb, xa:xb]
        if recorte.size == 0 or xb <= xa or yb <= ya:
            texto, confianca, aviso = "", 0.0, "Caixa fora da imagem; confira as dimensões-base do JSON."
        else:
            texto, confianca, aviso = ocr_confianca(recorte, 7)
        resultados.append({"Campo": campo["campo"], "Referência": campo["referencia"],
                           "OCR": texto, "CER": round(cer(campo["referencia"], texto), 4),
                           "WER": round(wer(campo["referencia"], texto), 4),
                           "Confiança": round(confianca, 2), "Aviso": aviso})
    return resultados

def zip_bytes(arquivos):

    mem=io.BytesIO()

    with zipfile.ZipFile(mem,"w",zipfile.ZIP_DEFLATED) as z:

        for nome,conteudo in arquivos.items(): z.writestr(nome,conteudo)

    mem.seek(0)

    return mem.getvalue()

# Interface enxuta: somente três fluxos principais.
st.title("Restauração regional de documentos")
st.caption("Pipeline experimental em TensorFlow/Keras. A CNN residual é o único modelo de restauração; o detector e o seletor regionais são modelos auxiliares separados.")

tab_dataset, tab_training, tab_restore = st.tabs(["🧪 Gerar dataset", "🧠 Treinar modelos", "🖼️ Restaurar imagem"])

# Dataset persistente: permite fechar/reabrir o Streamlit sem perder os exemplos gerados.
DATASET_TREINO_PATH = APP_DIR / "dataset_sintetico_treino.zip"


def criar_dataset(base_img, quantidade, intensidade, semente):
    rng = random.Random(int(semente))
    docs, pares, arquivos = [], [], {}
    limpo_base = base_img.convert("RGB")
    metadados = {"versao": 1, "quantidade": int(quantidade), "intensidade": float(intensidade), "semente": int(semente), "documentos": []}
    for i in range(int(quantidade)):
        dados = gerar_dados(i, rng)
        preenchida = escrever_campos(limpo_base, dados).convert("RGB")
        degradada = degradar(preenchida, rng, float(intensidade)).convert("RGB")
        nome = f"documento_{i+1:04d}"
        docs.append((nome, dados, preenchida.copy(), degradada.copy()))
        metadados["documentos"].append({"nome": nome, "dados": dados})
        clean_g, dirty_g = gray(preenchida), gray(degradada)
        h, w = clean_g.shape
        patch = 128
        for _ in range(3):
            if h >= patch and w >= patch:
                x = rng.randint(0, w-patch); y = rng.randint(0, h-patch)
                pares.append((dirty_g[y:y+patch,x:x+patch].copy(), clean_g[y:y+patch,x:x+patch].copy()))
            else:
                pares.append((cv2.resize(dirty_g,(patch,patch)), cv2.resize(clean_g,(patch,patch))))
        b1=io.BytesIO(); preenchida.save(b1,format="PNG")
        b2=io.BytesIO(); degradada.save(b2,format="PNG")
        arquivos[f"originais/{nome}.png"] = b1.getvalue()
        arquivos[f"degradados/{nome}.png"] = b2.getvalue()
        arquivos[f"ground_truth/{nome}.txt"] = ("DOCUMENTO SINTÉTICO — SEM VALIDADE\n"+"\n".join(f"{k}: {v}" for k,v in dados.items())).encode("utf-8")
    arquivos["metadados_dataset.json"] = json.dumps(metadados, ensure_ascii=False, indent=2).encode("utf-8")
    return docs, pares, arquivos


def contar_paginas_upload(arquivo):
    """Conta páginas sem renderizar todas as páginas do PDF para a memória."""
    nome = arquivo.name
    if nome.lower().endswith(".pdf"):
        dados = arquivo.getvalue()
        with fitz.open(stream=dados, filetype="pdf") as pdf:
            return len(pdf)
    return 1


def iterar_paginas_upload(arquivo, lado_maximo=1280):
    """Entrega uma página por vez; PDFs não ficam integralmente rasterizados na RAM."""
    nome = arquivo.name
    dados = arquivo.getvalue()
    if nome.lower().endswith(".pdf"):
        with fitz.open(stream=dados, filetype="pdf") as pdf:
            for indice, pagina in enumerate(pdf):
                largura, altura = float(pagina.rect.width), float(pagina.rect.height)
                escala = min(1.5, float(lado_maximo) / max(largura, altura, 1.0))
                pix = pagina.get_pixmap(matrix=fitz.Matrix(escala, escala), alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                img = limitar_resolucao_documento(img, lado_maximo)
                yield f"{Path(nome).stem}_pagina_{indice+1:03d}", img
                del img, pix
    else:
        img = Image.open(io.BytesIO(dados))
        img = limitar_resolucao_documento(img, lado_maximo)
        yield Path(nome).stem, img
        del img



def limitar_resolucao_documento(imagem, lado_maximo=1280):
    """Reduz imagens muito grandes antes de qualquer operação que consuma RAM."""
    imagem = ImageOps.exif_transpose(imagem).convert("RGB")
    w, h = imagem.size
    maior = max(w, h)
    if maior > lado_maximo:
        fator = lado_maximo / float(maior)
        novo = (max(1, int(w * fator)), max(1, int(h * fator)))
        imagem = imagem.resize(novo, Image.Resampling.LANCZOS)
    return imagem


def salvar_imagem_zip(zip_saida, nome, imagem, formato="PNG", qualidade=88):
    """Codifica e grava uma imagem por vez; não acumula bytes de todo o dataset."""
    buffer = io.BytesIO()
    if formato.upper() == "JPEG":
        imagem.convert("RGB").save(buffer, format="JPEG", quality=qualidade, optimize=False)
    else:
        imagem.save(buffer, format=formato, optimize=False)
    zip_saida.writestr(nome, buffer.getvalue())


def carregar_json_ground_truths(uploads_json):
    """Carrega JSONs de referência e indexa pelo nome do arquivo, sem extensão."""
    referencias = {}
    for arquivo in uploads_json or []:
        nome_base = Path(arquivo.name).stem.casefold()
        try:
            dados = json.loads(arquivo.getvalue().decode("utf-8-sig"))
        except Exception as erro:
            raise ValueError(f"Não foi possível ler o JSON '{arquivo.name}': {erro}")
        if not isinstance(dados, dict):
            raise ValueError(f"O JSON '{arquivo.name}' deve conter um objeto na raiz.")
        if nome_base in referencias:
            raise ValueError(f"Há mais de um JSON com o mesmo nome-base: '{Path(arquivo.name).stem}'.")
        referencias[nome_base] = dados
    return referencias


def selecionar_ground_truth_pagina(referencia, indice_pagina):
    """Seleciona anotação específica da página quando o JSON contém uma lista 'pages'."""
    if not isinstance(referencia, dict):
        return {}
    paginas = referencia.get("pages") or referencia.get("paginas")
    if isinstance(paginas, list):
        if indice_pagina >= len(paginas):
            raise ValueError(
                f"O JSON possui {len(paginas)} página(s), mas o PDF exige a anotação da página {indice_pagina + 1}."
            )
        pagina = paginas[indice_pagina]
        if not isinstance(pagina, dict):
            raise ValueError(f"A anotação da página {indice_pagina + 1} precisa ser um objeto JSON.")
        return pagina
    return referencia


def criar_dataset_documentos_enviados(uploads, variantes_por_documento, intensidade, semente,
                                      caminho_saida=None, progresso=None, uploads_json=None):
    """Gera o dataset em fluxo, sem manter todas as imagens e máscaras na memória."""
    caminho_saida = Path(caminho_saida or DATASET_TREINO_PATH)
    caminho_temp = caminho_saida.with_name(caminho_saida.stem + "_gerando.tmp")
    rng = random.Random(int(semente))
    metadados = {
        "versao": 3,
        "origem": "documentos_preenchidos_enviados_pelo_usuario",
        "quantidade_fontes": 0,
        "variantes_por_documento": int(variantes_por_documento),
        "intensidade": float(intensidade),
        "semente": int(semente),
        "resolucao_maxima": 1280,
        "documentos": []
    }

    referencias_json = carregar_json_ground_truths(uploads_json or [])
    nomes_documentos = {Path(upload.name).stem.casefold() for upload in uploads}
    faltantes = sorted(nome for nome in nomes_documentos if nome not in referencias_json)
    extras = sorted(nome for nome in referencias_json if nome not in nomes_documentos)
    if faltantes:
        lista = ", ".join(faltantes[:8])
        raise ValueError(
            "Falta JSON de ground truth para o(s) documento(s): " + lista +
            ". O PDF e o JSON precisam ter exatamente o mesmo nome-base."
        )
    if extras:
        lista = ", ".join(extras[:8])
        raise ValueError(
            "Há JSON(s) sem PDF correspondente: " + lista +
            ". Remova-os ou envie os PDFs com o mesmo nome-base."
        )

    quantidade_fontes = sum(contar_paginas_upload(upload) for upload in uploads)
    metadados["quantidade_fontes"] = quantidade_fontes
    metadados["ground_truth"] = {
        "formato": "JSON associado ao PDF pelo nome-base",
        "arquivos": [Path(upload.name).name for upload in uploads_json or []]
    }
    if quantidade_fontes < 4:
        raise ValueError("Envie pelo menos 4 documentos/páginas distintos para separar treino e teste.")

    total = quantidade_fontes * int(variantes_por_documento)
    concluidas = 0
    caminho_temp.parent.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(caminho_temp, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as zf:
            indice_fonte = 0
            for upload in uploads:
                referencia_documento = referencias_json[Path(upload.name).stem.casefold()]
                for indice_pagina, (nome_fonte, img_original) in enumerate(iterar_paginas_upload(upload, 1280)):
                    indice_fonte += 1
                    referencia_pagina = selecionar_ground_truth_pagina(referencia_documento, indice_pagina)
                    # Só uma página por vez é decodificada e processada.
                    limpa = limitar_resolucao_documento(img_original, 1280)
                    del img_original
                    fonte_id = f"fonte_{indice_fonte:04d}"
                    salvar_imagem_zip(zf, f"originais/{fonte_id}.png", limpa, "PNG")

                    # Cinza calculado uma única vez por documento-fonte.
                    cinza_limpo = gray(limpa).astype(np.uint8)
                    h, w = cinza_limpo.shape

                    for variacao in range(1, int(variantes_por_documento) + 1):
                        nome_doc = f"{fonte_id}_var_{variacao:02d}"
                        rng_var = random.Random(rng.randint(0, 2**31 - 1))

                        degradada_cinza, mascara_degradacao, mascaras_tipos = gerar_degradacao_com_mascara(
                            cinza_limpo, rng_var, retornar_tipos=True
                        )
                        # Algumas combinações aleatórias (por exemplo, desfoque
                        # sobre uma área já desfocada) podem alterar poucos pixels.
                        # Isso não deve interromper a geração de centenas de variantes.
                        diferenca_atual = float(np.mean(cv2.absdiff(cinza_limpo, degradada_cinza)))
                        if diferenca_atual < 0.8 or not np.any(mascara_degradacao):
                            # Reforço determinístico: mancha escura localizada + risco.
                            # Garante uma degradação efetiva sem depender da semente.
                            reforco = degradada_cinza.astype(np.float32)
                            mascara_reforco = np.zeros((h, w), np.uint8)
                            rng_reforco = np.random.default_rng(rng_var.randint(0, 2**31 - 1))
                            quantidade_manchas = 2
                            for _ in range(quantidade_manchas):
                                cx = int(rng_reforco.integers(max(1, int(w * 0.08)), max(2, int(w * 0.92))))
                                cy = int(rng_reforco.integers(max(1, int(h * 0.08)), max(2, int(h * 0.92))))
                                rx = max(5, int(w * rng_reforco.uniform(0.025, 0.055)))
                                ry = max(5, int(h * rng_reforco.uniform(0.012, 0.035)))
                                mancha = np.zeros((h, w), np.uint8)
                                cv2.ellipse(mancha, (cx, cy), (rx, ry),
                                            float(rng_reforco.uniform(0, 180)), 0, 360,
                                            255, -1, cv2.LINE_AA)
                                halo = cv2.GaussianBlur(mancha, (0, 0), max(2, min(h, w) * 0.012))
                                alpha_reforco = (halo.astype(np.float32) / 255.0) * 0.78
                                reforco = reforco * (1.0 - alpha_reforco) + 35.0 * alpha_reforco
                                mascara_reforco = np.maximum(mascara_reforco, halo)

                            # Risco diagonal visível para garantir variedade espacial.
                            x1 = int(w * rng_reforco.uniform(0.08, 0.35))
                            y1 = int(h * rng_reforco.uniform(0.15, 0.80))
                            x2 = min(w - 1, x1 + int(w * rng_reforco.uniform(0.15, 0.35)))
                            y2 = min(h - 1, y1 + int(h * rng_reforco.uniform(-0.12, 0.12)))
                            cv2.line(reforco, (x1, y1), (x2, y2), 25,
                                     max(2, int(min(h, w) * 0.003)), cv2.LINE_AA)
                            cv2.line(mascara_reforco, (x1, y1), (x2, y2), 255,
                                     max(4, int(min(h, w) * 0.005)), cv2.LINE_AA)

                            degradada_cinza = np.clip(reforco, 0, 255).astype(np.uint8)
                            mascara_degradacao = np.maximum(mascara_degradacao, mascara_reforco)
                            mascaras_tipos["manchas_escuras"] = np.maximum(
                                mascaras_tipos["manchas_escuras"], mascara_reforco
                            )
                            mascaras_tipos["riscos"] = np.maximum(
                                mascaras_tipos["riscos"],
                                cv2.dilate(mascara_reforco, np.ones((3, 3), np.uint8), iterations=1)
                            )

                        # Não aborta a criação por uma média global baixa: danos
                        # localizados podem ser fortes mesmo ocupando pouca área.
                        diferenca_atual = float(np.mean(cv2.absdiff(cinza_limpo, degradada_cinza)))
                        degradada = Image.fromarray(degradada_cinza).convert("RGB")
                        mascara_pil = Image.fromarray(mascara_degradacao.astype(np.uint8))

                        tipos_presentes = [nome for nome, m in mascaras_tipos.items() if np.any(m)]
                        diferenca_media = float(np.mean(cv2.absdiff(cinza_limpo, degradada_cinza)))
                        percentual_mascara = float(np.mean(mascara_degradacao > 0) * 100.0)
                        dados_meta = {
                            "diferenca_media_pixels": round(diferenca_media, 3),
                            "percentual_area_marcada": round(percentual_mascara, 3),
                            "source_id": fonte_id,
                            "arquivo_origem": nome_fonte,
                            "variacao": variacao,
                            "tipo_documento": "documento_preenchido_fornecido_pelo_usuario",
                            "tipos_degradacao": tipos_presentes,
                            "ground_truth_json": referencia_pagina
                        }
                        # Campos/texto também ficam no nível superior para compatibilidade
                        # com a rotina que calcula CER e WER no conjunto de teste.
                        for chave_gt in ("fields", "campos", "text", "texto", "transcription",
                                         "transcricao", "full_text", "texto_completo"):
                            if chave_gt in referencia_pagina:
                                dados_meta[chave_gt] = referencia_pagina[chave_gt]
                        metadados["documentos"].append({
                            "nome": nome_doc,
                            "source_id": fonte_id,
                            "arquivo_origem": nome_fonte,
                            "variacao": variacao,
                            "dados": dados_meta
                        })

                        # A imagem limpa da fonte já foi salva uma única vez em
                        # originais/{fonte_id}.png. Cada variante guarda só a degradada
                        # e sua máscara, evitando gravar 10 cópias idênticas do original.
                        salvar_imagem_zip(zf, f"degradados/{nome_doc}.png", degradada, "PNG")
                        salvar_imagem_zip(zf, f"mascaras/{nome_doc}.png", mascara_pil, "PNG")

                        concluidas += 1
                        if progresso is not None:
                            progresso.progress(concluidas / max(1, total),
                                               text=f"Gerando variante {concluidas}/{total}")

                        del degradada_cinza, mascara_degradacao, mascaras_tipos
                        del degradada, mascara_pil
                        gc.collect()

                    del cinza_limpo, limpa
                    gc.collect()

            zf.writestr("metadados_dataset.json",
                        json.dumps(metadados, ensure_ascii=False, indent=2).encode("utf-8"))

        # Só substitui o dataset anterior quando o novo ZIP terminou corretamente.
        os.replace(caminho_temp, caminho_saida)
    except Exception:
        try:
            if caminho_temp.exists():
                caminho_temp.unlink()
        except Exception:
            pass
        raise
    finally:
        gc.collect()

    return total, metadados


def carregar_dataset_persistido(caminho):
    """Reconstrói documentos e pares a partir do ZIP salvo pela aba de geração."""
    docs, pares = [], []
    with zipfile.ZipFile(caminho, "r") as zf:
        nomes = set(zf.namelist())
        if "metadados_dataset.json" not in nomes:
            raise ValueError("O ZIP não contém metadados_dataset.json. Gere o dataset nesta versão do aplicativo.")
        meta = json.loads(zf.read("metadados_dataset.json").decode("utf-8"))
        for item in meta.get("documentos", []):
            nome = item["nome"]
            nome_original_variante = f"originais/{nome}.png"
            nome_original_fonte = f"originais/{item.get('source_id', nome)}.png"
            caminho_original = (
                nome_original_variante if nome_original_variante in nomes
                else nome_original_fonte
            )
            limpa_bytes = zf.read(caminho_original)
            suja_bytes = zf.read(f"degradados/{nome}.png")
            limpa = Image.open(io.BytesIO(limpa_bytes)).convert("RGB")
            suja = Image.open(io.BytesIO(suja_bytes)).convert("RGB")
            dados_item = item.get("dados", {})
            if item.get("source_id") and not dados_item.get("source_id"):
                dados_item["source_id"] = item["source_id"]
            if item.get("arquivo_origem") and not dados_item.get("arquivo_origem"):
                dados_item["arquivo_origem"] = item["arquivo_origem"]
            nome_mascara = f"mascaras/{nome}.png"
            if nome_mascara in nomes:
                dados_item["mascara_degradacao_array"] = np.asarray(Image.open(io.BytesIO(zf.read(nome_mascara))).convert("L"), dtype=np.uint8)
            docs.append((nome, dados_item, limpa, suja))
            cg, dg = gray(limpa), gray(suja)
            h, w = cg.shape
            for j in range(3):
                rr = random.Random(int(meta.get("semente", 42)) + sum(ord(c) for c in nome) + j)
                if h >= 128 and w >= 128:
                    x = rr.randint(0, w-128); y = rr.randint(0, h-128)
                    pares.append((dg[y:y+128, x:x+128].copy(), cg[y:y+128, x:x+128].copy()))
                else:
                    pares.append((cv2.resize(dg, (128,128)), cv2.resize(cg, (128,128))))
    fontes = {d[1].get("source_id", d[0]) for d in docs}
    if len(fontes) < 4:
        raise ValueError("O dataset precisa ter pelo menos 4 documentos-fonte distintos para separar treino e teste sem vazamento entre variantes.")
    return docs, pares, meta


with tab_dataset:
    st.subheader("Gerar dataset a partir dos seus documentos preenchidos")
    st.write("Envie vários documentos já preenchidos de uma só vez. O aplicativo preserva o conteúdo original e cria cópias degradadas de cada arquivo, sem substituir nomes, datas ou outros campos por dados sintéticos.")
    dataset_uploads = st.file_uploader(
        "1. Selecione os documentos preenchidos (preferencialmente PDFs)",
        type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files=True,
        key="dataset_filled_documents"
    )
    dataset_ground_truth_uploads = st.file_uploader(
        "2. Selecione os JSONs de ground truth correspondentes",
        type=["json"],
        accept_multiple_files=True,
        key="dataset_ground_truth_documents",
        help="Cada JSON deve ter exatamente o mesmo nome-base do PDF correspondente. Exemplo: registro_001.pdf e registro_001.json."
    )
    if dataset_uploads:
        st.success(f"{len(dataset_uploads)} documento(s) enviado(s). PDFs são processados página por página.")
        st.info("O nome antes da extensão precisa coincidir: registro_001.pdf ↔ registro_001.json. O JSON será associado a todas as variantes degradadas daquele documento.")
        if dataset_ground_truth_uploads:
            st.success(f"{len(dataset_ground_truth_uploads)} JSON(s) de referência enviado(s).")
        with st.expander("Arquivos selecionados", expanded=False):
            for arq in dataset_uploads:
                st.write(f"• {arq.name} ({arq.size:,} bytes)")
        c1, c2, c3 = st.columns(3)
        with c1:
            ds_variantes = st.number_input("Variações degradadas por documento", min_value=1, max_value=10, value=10, step=1, key="ds_variantes_usuario")
        with c2:
            ds_int = st.slider("Intensidade das degradações", 0.1, 1.0, 0.6, 0.1, key="ds_int_usuario")
        with c3:
            ds_seed = st.number_input("Semente aleatória", min_value=0, max_value=999999, value=42, key="ds_seed_usuario")
        st.caption("Geração em fluxo: aceita seus 40 documentos-base e cria até 10 degradações por documento. Cada página é processada individualmente, com resolução máxima de 1280 px; o original limpo é armazenado uma única vez e compartilhado pelas 10 variantes.")
        if st.button("Aplicar degradações e salvar dataset", type="primary", key="generate_dataset_btn"):
            try:
                if not dataset_ground_truth_uploads:
                    raise ValueError("Envie também os arquivos JSON de ground truth correspondentes aos documentos.")
                barra = st.progress(0.0, text="Validando PDFs e JSONs...")
                with st.spinner("Gerando e gravando cada imagem diretamente no ZIP..."):
                    total_gerado, meta_gen = criar_dataset_documentos_enviados(
                        dataset_uploads, int(ds_variantes), float(ds_int), int(ds_seed),
                        caminho_saida=DATASET_TREINO_PATH, progresso=barra,
                        uploads_json=dataset_ground_truth_uploads
                    )
                    st.session_state["dataset_only_n"] = total_gerado
                    st.session_state["dataset_only_meta"] = {
                        "intensidade": ds_int, "semente": ds_seed,
                        "fontes": meta_gen["quantidade_fontes"]
                    }
                barra.empty()
                st.success(f"Dataset salvo em {DATASET_TREINO_PATH.name}: {meta_gen['quantidade_fontes']} documentos/páginas-base e {total_gerado} versões degradadas.")
                st.info("Os PDFs, os originais renderizados, as versões degradadas, as máscaras e os ground truths associados foram registrados no dataset. O dataset anterior, se existente, foi substituído pelo novo.")
            except Exception as e:
                st.error(f"Não foi possível gerar/salvar o dataset: {type(e).__name__}: {e}")
    else:
        st.info("Selecione vários documentos já preenchidos. Para avaliar corretamente, envie pelo menos 4 documentos-fonte diferentes.")
    if DATASET_TREINO_PATH.exists():
        try:
            with zipfile.ZipFile(DATASET_TREINO_PATH, "r") as zf:
                meta_salva = json.loads(zf.read("metadados_dataset.json").decode("utf-8"))
            st.info(f"Dataset disponível: {DATASET_TREINO_PATH.name} — {meta_salva.get('quantidade_fontes', len(meta_salva.get('documentos', [])))} fonte(s), {len(meta_salva.get('documentos', []))} versão(ões) degradadas.")
            st.download_button("Baixar dataset salvo (.zip)", DATASET_TREINO_PATH.read_bytes(), file_name="dataset_sintetico_treino.zip", mime="application/zip", key="download_saved_dataset")
        except Exception as e:
            st.warning(f"O dataset salvo não pôde ser lido: {e}")

with tab_training:
    st.subheader("Treinar e comparar as arquiteturas")
    st.write("Esta etapa não gera novos documentos. Primeiro, treine os três modelos especializados como referência. Depois, use “Treinar CNN multitarefa e comparar” para treinar a alternativa com pesos compartilhados usando a mesma divisão por documento.")
    if not DATASET_TREINO_PATH.exists():
        st.warning("Nenhum dataset persistido foi encontrado. Abra a aba ‘Gerar dataset’ e gere um conjunto antes de treinar.")
    else:
        try:
            with zipfile.ZipFile(DATASET_TREINO_PATH,"r") as zf:
                meta_preview=json.loads(zf.read("metadados_dataset.json").decode("utf-8"))
            st.write(f"Dataset carregado: **{len(meta_preview.get('documentos', []))} documentos**. Arquivo: `{DATASET_TREINO_PATH.name}`.")
            try:
                versao_tf, gpus_tf, cpus_tf = obter_informacoes_dispositivo()
                st.caption(f"TensorFlow {versao_tf} · Dispositivo de treinamento: " + (", ".join(gpus_tf) if gpus_tf else "CPU — GPU não reconhecida pelo TensorFlow"))
                if not gpus_tf:
                    st.info("O treinamento continuará na CPU. Para usar uma GPU NVIDIA, o TensorFlow precisa reconhecer CUDA/cuDNN no mesmo ambiente Python do Streamlit. Ter uma GPU no computador, por si só, não garante que ela esteja disponível para o TensorFlow.")
            except Exception as erro_dispositivo:
                st.warning(f"Não foi possível consultar o dispositivo de treinamento: {erro_dispositivo}")
            a,b=st.columns(2)
            with a: train_epochs=st.number_input("Épocas de treinamento",min_value=1,max_value=100,value=10,key="train_epochs")
            with b: train_seed=st.number_input("Semente para divisão treino/teste",min_value=0,max_value=999999,value=42,key="train_seed")
            if st.button("Treinar CNN restauradora, detector e seletor",type="primary",key="train_models_btn"):
                with st.spinner("Carregando dataset persistido..."):
                    docs,_,meta_loaded=carregar_dataset_persistido(DATASET_TREINO_PATH)
                grupos = {}
                for doc in docs:
                    source_id = doc[1].get("source_id", doc[0])
                    grupos.setdefault(source_id, []).append(doc)
                ids_fontes = list(grupos)
                random.Random(int(train_seed)).shuffle(ids_fontes)
                n_fontes_teste = max(1, round(len(ids_fontes) * 0.2))
                fontes_teste = set(ids_fontes[-n_fontes_teste:])
                teste_docs = [doc for doc in docs if doc[1].get("source_id", doc[0]) in fontes_teste]
                treino_docs = [doc for doc in docs if doc[1].get("source_id", doc[0]) not in fontes_teste]
                if len(treino_docs) < 3 or not teste_docs:
                    raise ValueError("São necessários pelo menos 4 documentos-fonte distintos para formar treino e teste.")
                status=st.progress(0,text="Preparando pares de treino da CNN restauradora...")
                pares_treino=[]
                fontes_limpa={}
                total_pares_docs=len(treino_docs)
                for indice_doc,(nome,dados,limpa,suja) in enumerate(treino_docs, start=1):
                    cg=gray(limpa); dg=gray(suja); h,w=cg.shape
                    fonte=dados.get("source_id",nome) if isinstance(dados,dict) else nome
                    fontes_limpa.setdefault(fonte, limpa)
                    for j in range(2):
                        rr=random.Random(int(train_seed)+sum(ord(ch) for ch in nome)+j)
                        if h>=128 and w>=128:
                            x=rr.randint(0,w-128); y=rr.randint(0,h-128)
                            pares_treino.append((dg[y:y+128,x:x+128].copy(),cg[y:y+128,x:x+128].copy()))
                        else:
                            pares_treino.append((cv2.resize(dg,(128,128)),cv2.resize(cg,(128,128))))
                    status.progress(0.30*indice_doc/max(1,total_pares_docs),text=f"Preparando pares: documento {indice_doc}/{total_pares_docs} · {len(pares_treino)} recortes")
                # Exemplos sem degradação ensinam a rede a preservar páginas limpas.
                for fonte, limpa in fontes_limpa.items():
                    cg=gray(limpa); h,w=cg.shape
                    rr=random.Random(int(train_seed)+sum(ord(ch) for ch in str(fonte))+991)
                    if h>=128 and w>=128:
                        x=rr.randint(0,w-128); y=rr.randint(0,h-128)
                        patch=cg[y:y+128,x:x+128].copy()
                    else:
                        patch=cv2.resize(cg,(128,128))
                    pares_treino.append((patch.copy(),patch.copy()))
                status.progress(0.32,text=f"Pares preparados: {len(pares_treino)} (incluindo {len(fontes_limpa)} exemplos limpos). Treinando CNN...")
                cnn_path=APP_DIR/"modeloPOC.keras"
                hist,cnn=treinar_modelo_comparacao(pares_treino,"CNN residual",int(train_epochs),cnn_path,progresso=status)
                del pares_treino
                gc.collect()
                status.progress(0.48,text="Treinando detector CNN e seletor regional...")
                # O detector também recebe documentos limpos com máscara-alvo totalmente zerada.
                docs_detector=list(treino_docs)
                for fonte, limpa in fontes_limpa.items():
                    dados_limpos={"source_id":fonte,"mascara_degradacao_array":np.zeros(gray(limpa).shape,dtype=np.uint8),"amostra_limpa":True,"tipos_degradacao":[]}
                    docs_detector.append((f"{fonte}_limpo",dados_limpos,limpa,limpa))
                detector,seletor=treinar_modelos_regionais(docs_detector,epocas=int(train_epochs),progresso=status)
                del docs_detector
                gc.collect()
                status.progress(0.75,text="Avaliando restauração e OCR nos documentos reservados para teste...")
                resultados=[]
                visualizacoes_teste=[]
                for indice_teste,(nome,dados,limpa,suja) in enumerate(teste_docs, start=1):
                    orig=gray(suja)
                    limpa_gray=gray(limpa)
                    cand=restaurar_com_modelo_comparacao(orig,cnn)
                    global_img=tratamento_global_comparacao(orig)
                    prob,mask,regions=detectar_com_modelo_neural(orig,detector,limiar=0.58,mascara_texto=None)
                    final,alpha,summary=tratar_regioes_com_seletor(orig,cand,prob,regions,seletor)
                    metricas=metricas_imagem(limpa_gray,final)
                    gt_mask=dados.get("mascara_degradacao_array") if isinstance(dados,dict) else None
                    seg=metricas_segmentacao(gt_mask,mask) if gt_mask is not None else None

                    # OCR executado automaticamente nas três versões do documento de teste.
                    referencia_ocr=extrair_texto_referencia_dataset(dados)
                    ocr_original=avaliar_ocr_documento(orig,referencia_ocr)
                    ocr_global=avaliar_ocr_documento(global_img,referencia_ocr)
                    ocr_regional=avaliar_ocr_documento(final,referencia_ocr)
                    resultados.append({
                        "documento":nome,
                        "metricas_imagem":metricas,
                        "metricas_segmentacao":seg,
                        "regioes_detectadas":len(regions),
                        "tratamentos":summary,
                        "OCR_original":ocr_original,
                        "OCR_global":ocr_global,
                        "OCR_regional":ocr_regional
                    })
                    visualizacoes_teste.append({
                        "documento":nome,
                        "original_limpo":limpa_gray,
                        "entrada_degradada":orig,
                        "tratamento_global":global_img,
                        "tratamento_regional":final,
                        "mascara_prevista":mask
                    })
                    status.progress(0.75 + 0.23*indice_teste/max(1,len(teste_docs)),
                                    text=f"Teste {indice_teste}/{len(teste_docs)}: restauração e OCR")

                metricas_seg_validas=[r["metricas_segmentacao"] for r in resultados if r.get("metricas_segmentacao")]
                media_seg={k:round(float(np.mean([m[k] for m in metricas_seg_validas])),4) for k in ("Precisão","Recall","F1/Dice","IoU")} if metricas_seg_validas else None
                resumo_ocr={}
                for versao,chave in [("Original degradado","OCR_original"),("Tratamento global","OCR_global"),("Tratamento regional","OCR_regional")]:
                    itens=[r[chave] for r in resultados if r.get(chave) and r[chave].get("CER") is not None and r[chave].get("WER") is not None]
                    resumo_ocr[versao]={
                        "CER médio":round(float(np.mean([x["CER"] for x in itens])),4) if itens else None,
                        "WER médio":round(float(np.mean([x["WER"] for x in itens])),4) if itens else None,
                        "Documentos avaliados":len(itens)
                    }
                resumo={"dataset":DATASET_TREINO_PATH.name,"documentos_total":len(docs),"documentos_treino":[d[0] for d in treino_docs],"documentos_teste":[d[0] for d in teste_docs],"semente_divisao":int(train_seed),"criterio":"separação por documento-fonte; documentos de teste não entram no treinamento","epocas":int(train_epochs),"amostras_identidade_limpa":len(fontes_limpa),"modelos":{"restauracao":cnn_path.name,"detector":MODELO_DETECTOR_DEGRADACOES.name,"seletor":MODELO_SELETOR_TRATAMENTO.name},"historico_cnn":hist,"media_metricas_segmentacao_teste":media_seg,"metricas_ocr_teste":resumo_ocr,"resultados_teste":resultados}
                (APP_DIR/"resumo_treinamento.json").write_text(json.dumps(resumo,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
                status.progress(1.0,text="Treinamento e avaliação concluídos")
                st.session_state["training_summary"]=resumo
                st.session_state["training_test_visuals"]=visualizacoes_teste
                st.success("Treinamento, avaliação dos documentos de teste e OCR concluídos. Os três modelos foram salvos na pasta do aplicativo.")
        except Exception as e:
            st.error(f"Não foi possível preparar o dataset: {type(e).__name__}: {e}")

    # Avaliação independente: reutiliza os modelos persistidos e não executa fit/treinamento.
    st.divider()
    st.subheader("Executar somente a avaliação dos documentos de teste")
    st.write("Reexecuta a restauração, a segmentação e o OCR no conjunto de teste usando os modelos já salvos. Nenhuma rede é treinada nesta etapa.")
    st.caption("São necessários o dataset persistido e os três arquivos de modelo gerados pelo treinamento anterior.")
    modelos_disponiveis = (APP_DIR/"modeloPOC.keras").exists() and MODELO_DETECTOR_DEGRADACOES.exists() and MODELO_SELETOR_TRATAMENTO.exists()
    if not modelos_disponiveis:
        st.warning("Ainda não foram encontrados os três modelos salvos. Execute o treinamento completo pelo menos uma vez.")
    if st.button("Executar somente os testes", type="primary", key="run_test_only_btn", disabled=not (DATASET_TREINO_PATH.exists() and modelos_disponiveis)):
        try:
            barra_teste = st.progress(0.0, text="Carregando dataset e divisão de teste...")
            docs_todos, _, meta_teste = carregar_dataset_persistido(DATASET_TREINO_PATH)
            resumo_path = APP_DIR/"resumo_treinamento.json"
            resumo_existente = {}
            if resumo_path.exists():
                try:
                    resumo_existente = json.loads(resumo_path.read_text(encoding="utf-8"))
                except Exception:
                    resumo_existente = {}

            # Prioriza a lista exata salva no treinamento. Assim, a avaliação separada
            # usa os mesmos documentos, sem recalcular uma divisão diferente.
            nomes_teste_salvos = resumo_existente.get("documentos_teste", [])
            mapa_docs = {d[0]: d for d in docs_todos}
            if nomes_teste_salvos and all(nome in mapa_docs for nome in nomes_teste_salvos):
                teste_docs_separado = [mapa_docs[nome] for nome in nomes_teste_salvos]
                nomes_treino_salvos = resumo_existente.get("documentos_treino", [])
                semente_usada = resumo_existente.get("semente_divisao", int(train_seed))
            else:
                grupos_sep = {}
                for doc in docs_todos:
                    fonte = doc[1].get("source_id", doc[0])
                    grupos_sep.setdefault(fonte, []).append(doc)
                ids_sep = list(grupos_sep)
                random.Random(int(train_seed)).shuffle(ids_sep)
                n_teste_sep = max(1, round(len(ids_sep)*0.2))
                fontes_teste_sep = set(ids_sep[-n_teste_sep:])
                teste_docs_separado = [d for d in docs_todos if d[1].get("source_id", d[0]) in fontes_teste_sep]
                nomes_teste_salvos = [d[0] for d in teste_docs_separado]
                nomes_treino_salvos = [d[0] for d in docs_todos if d[1].get("source_id", d[0]) not in fontes_teste_sep]
                semente_usada = int(train_seed)
                if not teste_docs_separado:
                    raise ValueError("Não foi possível reconstruir o conjunto de teste. Verifique se o dataset é o mesmo usado no treinamento.")

            barra_teste.progress(0.08, text="Carregando modelos salvos (sem treinamento)...")
            tf = obter_tensorflow()
            cnn_teste = tf.keras.models.load_model(str(APP_DIR/"modeloPOC.keras"), compile=False)
            detector_teste = tf.keras.models.load_model(str(MODELO_DETECTOR_DEGRADACOES), compile=False)
            seletor_teste = tf.keras.models.load_model(str(MODELO_SELETOR_TRATAMENTO), compile=False)

            resultados_sep = []
            visuais_sep = []
            for indice_teste, (nome, dados, limpa, suja) in enumerate(teste_docs_separado, start=1):
                orig = gray(suja)
                limpa_gray = gray(limpa)
                candidata = restaurar_com_modelo_comparacao(orig, cnn_teste)
                global_img = tratamento_global_comparacao(orig)
                prob, mask, regions = detectar_com_modelo_neural(orig, detector_teste, limiar=0.58, mascara_texto=None)
                final, alpha, summary = tratar_regioes_com_seletor(orig, candidata, prob, regions, seletor_teste)
                metricas = metricas_imagem(limpa_gray, final)
                gt_mask = dados.get("mascara_degradacao_array") if isinstance(dados, dict) else None
                seg = metricas_segmentacao(gt_mask, mask) if gt_mask is not None else None

                referencia_ocr = extrair_texto_referencia_dataset(dados)
                ocr_original = avaliar_ocr_documento(orig, referencia_ocr)
                ocr_global = avaliar_ocr_documento(global_img, referencia_ocr)
                ocr_regional = avaliar_ocr_documento(final, referencia_ocr)
                resultados_sep.append({
                    "documento": nome, "metricas_imagem": metricas,
                    "metricas_segmentacao": seg, "regioes_detectadas": len(regions),
                    "tratamentos": summary, "OCR_original": ocr_original,
                    "OCR_global": ocr_global, "OCR_regional": ocr_regional
                })
                visuais_sep.append({
                    "documento": nome, "original_limpo": limpa_gray,
                    "entrada_degradada": orig, "tratamento_global": global_img,
                    "tratamento_regional": final, "mascara_prevista": mask
                })
                barra_teste.progress(0.08 + 0.82*indice_teste/max(1, len(teste_docs_separado)),
                                     text=f"Avaliando documento {indice_teste}/{len(teste_docs_separado)}: {nome}")

            seg_validas_sep = [r["metricas_segmentacao"] for r in resultados_sep if r.get("metricas_segmentacao")]
            media_seg_sep = {k: round(float(np.mean([m[k] for m in seg_validas_sep])), 4)
                             for k in ("Precisão", "Recall", "F1/Dice", "IoU")} if seg_validas_sep else None
            resumo_ocr_sep = {}
            for versao, chave in [("Original degradado", "OCR_original"), ("Tratamento global", "OCR_global"), ("Tratamento regional", "OCR_regional")]:
                itens = [r[chave] for r in resultados_sep if r.get(chave) and r[chave].get("CER") is not None and r[chave].get("WER") is not None]
                resumo_ocr_sep[versao] = {
                    "CER médio": round(float(np.mean([x["CER"] for x in itens])), 4) if itens else None,
                    "WER médio": round(float(np.mean([x["WER"] for x in itens])), 4) if itens else None,
                    "Documentos avaliados": len(itens)
                }

            resumo_final = dict(resumo_existente)
            resumo_final.update({
                "dataset": DATASET_TREINO_PATH.name,
                "documentos_total": len(docs_todos),
                "documentos_treino": nomes_treino_salvos,
                "documentos_teste": nomes_teste_salvos,
                "semente_divisao": int(semente_usada),
                "criterio": "separação por documento-fonte; documentos de teste não entram no treinamento",
                "modelos": {"restauracao": "modeloPOC.keras", "detector": MODELO_DETECTOR_DEGRADACOES.name, "seletor": MODELO_SELETOR_TRATAMENTO.name},
                "media_metricas_segmentacao_teste": media_seg_sep,
                "metricas_ocr_teste": resumo_ocr_sep,
                "resultados_teste": resultados_sep,
                "avaliacao_separada": True,
                "avaliacao_separada_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            })
            resumo_path.write_text(json.dumps(resumo_final, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            st.session_state["training_summary"] = resumo_final
            st.session_state["training_test_visuals"] = visuais_sep
            barra_teste.progress(1.0, text="Avaliação independente concluída")
            st.success(f"Avaliação concluída para {len(teste_docs_separado)} documento(s) de teste. Os modelos foram apenas carregados; nenhum treinamento foi executado.")
            del cnn_teste, detector_teste, seletor_teste
            gc.collect()
        except Exception as e:
            st.error(f"Não foi possível executar somente os testes: {type(e).__name__}: {e}")

    if st.session_state.get("training_summary"):
        resumo=st.session_state["training_summary"]
        c1,c2,c3=st.columns(3)
        c1.metric("Documentos de treino",len(resumo["documentos_treino"]))
        c2.metric("Documentos de teste",len(resumo["documentos_teste"]))
        c3.metric("Épocas",resumo["epocas"])
        st.write("**Modelos salvos:** `modeloPOC.keras`, `modelo_detector_degradacoes.keras` e `modelo_seletor_tratamento.keras`. Se a lógica de geração das máscaras foi alterada, gere novamente o dataset e treine os modelos auxiliares para não reutilizar rótulos antigos.")
        if resumo.get("media_metricas_segmentacao_teste"):
            st.write("**Métricas médias de segmentação no conjunto de teste**")
            st.dataframe([resumo["media_metricas_segmentacao_teste"]],width="stretch",hide_index=True)
        else:
            st.info("As máscaras de referência não estavam disponíveis nos documentos de teste; IoU, Dice, precisão e recall não foram calculados.")
        st.write("**CER e WER médios no conjunto de teste — OCR automático (RapidOCR)**")
        st.caption("O OCR é executado no documento degradado, no tratamento global e no tratamento regional. As médias consideram somente documentos que possuem texto de referência nos metadados.")
        st.dataframe([{"Versão":versao, **metricas} for versao,metricas in resumo.get("metricas_ocr_teste",{}).items()],
                     width="stretch",hide_index=True)
        st.write("**Resultados quantitativos por documento de teste**")
        linhas_teste=[]
        for item in resumo["resultados_teste"]:
            for versao,chave in [("Original degradado","OCR_original"),("Tratamento global","OCR_global"),("Tratamento regional","OCR_regional")]:
                o=item.get(chave,{})
                linhas_teste.append({"Documento":item["documento"],"Versão":versao,"CER":o.get("CER"),"WER":o.get("WER"),
                                     "Confiança OCR":o.get("Confiança"),"Regiões":item.get("regioes_detectadas")})
        st.dataframe(linhas_teste,width="stretch",hide_index=True)
        for item in resumo["resultados_teste"]:
            with st.expander(f"Inspecionar documento de teste — {item['documento']}"):
                st.write("**OCR — documento degradado**")
                st.text(item.get("OCR_original",{}).get("OCR",""))
                st.write("**OCR — tratamento global**")
                st.text(item.get("OCR_global",{}).get("OCR",""))
                st.write("**OCR — tratamento regional**")
                st.text(item.get("OCR_regional",{}).get("OCR",""))
                st.write("**Resumo de regiões e tratamentos**")
                st.write(item.get("tratamentos",[]))
        visuais=st.session_state.get("training_test_visuals",[])
        if visuais:
            st.subheader("Visualização dos documentos reservados para teste")
            st.caption("Esses documentos não participaram do treinamento. Cada linha mostra a referência limpa, a entrada degradada e as duas restaurações avaliadas.")
            for visual in visuais:
                with st.expander(f"Imagens — {visual['documento']}"):
                    c1,c2=st.columns(2)
                    with c1:
                        st.image(visual["original_limpo"],caption="Referência limpa",use_container_width=True)
                        st.image(visual["tratamento_global"],caption="Tratamento global",use_container_width=True)
                    with c2:
                        st.image(visual["entrada_degradada"],caption="Entrada degradada",use_container_width=True)
                        st.image(visual["tratamento_regional"],caption="Tratamento regional",use_container_width=True)
                    st.image(visual["mascara_prevista"],caption="Máscara prevista pelo detector",use_container_width=True)
        st.download_button("Baixar resumo do treinamento (.json)",json.dumps(resumo,ensure_ascii=False,indent=2,default=str),file_name="resumo_treinamento.json",mime="application/json",key="download_training_summary")

    st.divider()
    st.subheader("Comparar arquitetura multitarefa com os três modelos separados")
    st.write("Treina uma única CNN com extrator compartilhado e três saídas: restauração, máscara de degradação e classe de tratamento. A comparação usa a mesma divisão por documento definida pela semente acima.")
    if st.button("Treinar CNN multitarefa e comparar", type="primary", key="train_multitask_compare_btn"):
        try:
            if not DATASET_TREINO_PATH.exists():
                raise FileNotFoundError("Gere primeiro o dataset na aba anterior.")
            docs_cmp, _, _ = carregar_dataset_persistido(DATASET_TREINO_PATH)
            grupos_cmp = {}
            for doc in docs_cmp:
                source_id = doc[1].get("source_id", doc[0])
                grupos_cmp.setdefault(source_id, []).append(doc)
            ids_cmp = list(grupos_cmp)
            random.Random(int(st.session_state.get("train_seed",42))).shuffle(ids_cmp)
            nt_fontes_cmp = max(1, round(len(ids_cmp) * 0.2))
            fontes_teste_cmp = set(ids_cmp[-nt_fontes_cmp:])
            teste_cmp = [doc for doc in docs_cmp if doc[1].get("source_id", doc[0]) in fontes_teste_cmp]
            treino_cmp = [doc for doc in docs_cmp if doc[1].get("source_id", doc[0]) not in fontes_teste_cmp]
            if len(treino_cmp)<3 or not teste_cmp:
                raise ValueError("São necessários pelo menos 4 documentos-fonte distintos para comparar.")
            barra=st.progress(0,text="Treinando a CNN multitarefa...")
            multi_path=APP_DIR/"modeloPOC_multitarefa.keras"
            modelo_multi,hist_multi,_=treinar_modelo_multitarefa(treino_cmp,int(st.session_state.get("train_epochs",10)),multi_path,int(st.session_state.get("train_seed",42)),barra)
            barra.progress(0.7,text="Avaliando a CNN multitarefa em documentos reservados...")
            res_multi=avaliar_multitarefa_em_documentos(teste_cmp,modelo_multi)
            # Se os modelos separados já existem, avalia o pipeline completo no mesmo teste.
            res_sep=[]
            if (APP_DIR/"modeloPOC.keras").exists() and MODELO_DETECTOR_DEGRADACOES.exists() and MODELO_SELETOR_TRATAMENTO.exists():
                tf=obter_tensorflow()
                cnn_sep=tf.keras.models.load_model(str(APP_DIR/"modeloPOC.keras"),compile=False)
                det_sep=tf.keras.models.load_model(str(MODELO_DETECTOR_DEGRADACOES),compile=False)
                sel_sep=tf.keras.models.load_model(str(MODELO_SELETOR_TRATAMENTO),compile=False)
                for nome,_,limpa,suja in teste_cmp:
                    orig=gray(suja); cand=restaurar_com_modelo_comparacao(orig,cnn_sep)
                    prob,mask,regs=detectar_com_modelo_neural(orig,det_sep,limiar=0.58,mascara_texto=None)
                    final,alpha,summary=tratar_regioes_com_seletor(orig,cand,prob,regs,sel_sep)
                    res_sep.append({"documento":nome,"metricas":metricas_imagem(gray(limpa),final),"regioes_detectadas":len(regs)})
            comparacao={"dataset":DATASET_TREINO_PATH.name,"semente":int(st.session_state.get("train_seed",42)),"treino_documentos":[d[0] for d in treino_cmp],"teste_documentos":[d[0] for d in teste_cmp],"multitarefa":{"modelo":multi_path.name,"historico":hist_multi,"resultados":res_multi},"tres_modelos":{"resultados":res_sep,"avaliado":bool(res_sep)},"observacao":"A comparação de métricas é válida apenas se ambos os sistemas tiverem sido treinados com a mesma divisão e configuração de dados."}
            (APP_DIR/"comparacao_arquiteturas.json").write_text(json.dumps(comparacao,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
            st.session_state["architecture_comparison"]=comparacao
            barra.progress(1.0,text="Comparação concluída")
            st.success(f"CNN multitarefa salva em {multi_path.name}.")
        except Exception as e:
            st.error(f"Falha na comparação: {type(e).__name__}: {e}")
    if st.session_state.get("architecture_comparison"):
        comp=st.session_state["architecture_comparison"]
        st.write("**Resultados da CNN multitarefa**")
        st.dataframe(comp["multitarefa"]["resultados"], width="stretch")
        if comp["tres_modelos"]["avaliado"]:
            st.write("**Resultados dos três modelos separados**")
            st.dataframe(comp["tres_modelos"]["resultados"], width="stretch")
        else:
            st.info("Para comparar os resultados lado a lado, treine primeiro os três modelos separados nesta aba. A CNN multitarefa já foi avaliada independentemente.")
        st.download_button("Baixar comparação (.json)",json.dumps(comp,ensure_ascii=False,indent=2,default=str),file_name="comparacao_arquiteturas.json",mime="application/json",key="download_architecture_comparison")

with tab_restore:
    st.subheader("Restaurar imagem com os modelos treinados")
    st.caption("Esta aba não treina modelos. Usa modeloPOC.keras para restauração e os arquivos próprios do detector e seletor, todos na pasta do código.")
    upload=st.file_uploader("Documento degradado",type=["png","jpg","jpeg","tif","tiff"],key="restore_input")
    referencia_usuario=st.text_area("Ground truth / transcrição correta (opcional)",height=120,key="restore_ground_truth",help="Insira a transcrição correta do documento. Ela é usada somente para calcular CER/WER, nunca para segmentar, selecionar ou restaurar regiões.")
    if upload and st.button("Detectar regiões e restaurar",type="primary",width="stretch"):
        try:
            with st.spinner("Executando OCR, detector neural, tratamentos regionais e fusão..."):
                img=ler_imagem_upload(upload); original=gray(img)
                nome,cnn,caminho=carregar_modelo_restauracao_disponivel()
                if not MODELO_DETECTOR_DEGRADACOES.exists() or not MODELO_SELETOR_TRATAMENTO.exists():
                    raise FileNotFoundError("Detector/seletor não encontrados. Treine os três modelos na aba Treinar modelos antes de restaurar.")
                tf=obter_tensorflow()
                detector=tf.keras.models.load_model(str(MODELO_DETECTOR_DEGRADACOES),compile=False)
                seletor=tf.keras.models.load_model(str(MODELO_SELETOR_TRATAMENTO),compile=False)
                candidata=restaurar_com_modelo_comparacao(original,cnn)
                global_img=tratamento_global_comparacao(original)
                mascara_texto,caixas_texto=mascara_protecao_texto(original)
                prob,mask,regions=detectar_com_modelo_neural(original,detector,limiar=0.58,mascara_texto=None)
                if not regions:
                    st.warning("O detector não encontrou regiões acima do limiar. Isso pode indicar degradação fora do domínio de treino; não serão inventadas caixas com base na diferença da CNN.")
                final,alpha,summary=tratar_regioes_com_seletor(original,candidata,prob,regions,seletor)
                # Mesma visualização do pipeline: pixels previstos como degradação ficam destacados em vermelho.
                mascara_visual=cv2.cvtColor(original,cv2.COLOR_GRAY2RGB)
                mascara_binaria=(np.asarray(mask)>0)
                mascara_visual[mascara_binaria]=[255,45,45]
                diagnostico_detector = getattr(detectar_com_modelo_neural, "ultimo_diagnostico", {})
                graph={"nodes":[{"id":"entrada","tipo":"imagem","nome":upload.name},{"id":"ocr","tipo":"protecao_texto","caixas":len(caixas_texto),"observacao":"Máscara de texto informativa; não define as degradações"},{"id":"detector","tipo":"detector_cnn","modelo":MODELO_DETECTOR_DEGRADACOES.name,"diagnostico":diagnostico_detector},{"id":"mascara","tipo":"mascara_degradacoes_prevista","pixels_previstos":int(mascara_binaria.sum()),"regioes":len(regions),"fracao_pixels_marcados":diagnostico_detector.get("fracao_pixels_marcados")},{"id":"caixas","tipo":"regioes","quantidade":len(regions)},{"id":"seletor","tipo":"seletor_cnn","tratamentos":summary},{"id":"fusao","tipo":"composicao","metodo":"máscara probabilística e transições gaussianas"},{"id":"saida","tipo":"imagem_restaurada","modelo":caminho.name}],"edges":[{"source":a,"target":b} for a,b in zip(["entrada","ocr","detector","mascara","caixas","seletor","fusao"],["ocr","detector","mascara","caixas","seletor","fusao","saida"])]}
                st.session_state["restore_result"]={"name":upload.name,"original":original,"candidate":candidata,"global":global_img,"final":final,"prob":prob,"mask":mask,"mascara_visual":mascara_visual,"regions":regions,"summary":summary,"text_boxes":caixas_texto,"graph":graph,"path":caminho}
        except Exception as e: st.error(f"Falha na restauração: {type(e).__name__}: {e}")
    res=st.session_state.get("restore_result")
    if res and upload and res["name"]==upload.name:
        st.success(f"Modelo de restauração carregado: {res['path'].name}")
        try:
            meta=res["path"].stat()
            st.caption(f"Arquivo ativo: {res['path']} · modificado: {__import__('datetime').datetime.fromtimestamp(meta.st_mtime).strftime('%Y-%m-%d %H:%M:%S')} · {meta.st_size:,} bytes")
        except Exception:
            st.caption(f"Arquivo ativo: {res['path']}")
        m1,m2,m3=st.columns(3)
        m1.metric("Regiões detectadas", len(res["regions"]))
        m2.metric("Caixas de texto protegidas", len(res["text_boxes"]))
        m3.metric("Tratamentos aplicados", len(res["summary"]))

        st.subheader("Avaliação quantitativa do OCR")
        st.markdown("**Avaliação por campos usando os arquivos de referência JSON**")
        st.caption("Envie o JSON correspondente ao documento. O aplicativo usa o texto esperado e as coordenadas bbox para executar o OCR campo a campo, sem precisar digitar a transcrição completa.")
        json_referencia = st.file_uploader("Arquivo JSON de referência (DNV, DO, certidão de nascimento ou certidão de óbito)", type=["json", "txt"], key="restore_json_reference")
        if json_referencia is not None:
            try:
                dados_ref, campos_ref = carregar_referencia_campos_json(json_referencia)
                tipo_ref = dados_ref.get("source_template", dados_ref.get("template_id", "desconhecido"))
                st.info(f"Tipo detectado: {tipo_ref} · Campos textuais com coordenadas: {len(campos_ref)}")
                if campos_ref:
                    max_x = max(c["bbox"][2] for c in campos_ref)
                    max_y = max(c["bbox"][3] for c in campos_ref)
                    cdim1, cdim2 = st.columns(2)
                    largura_base = cdim1.number_input("Largura de referência das coordenadas", min_value=1, value=int(max_x), step=10, key="ocr_bbox_width")
                    altura_base = cdim2.number_input("Altura de referência das coordenadas", min_value=1, value=int(max_y), step=10, key="ocr_bbox_height")
                    st.caption("As caixas e os textos do JSON são a ground truth. Os valores iniciais são inferidos pelas caixas; se os recortes ficarem deslocados, informe a largura e a altura originais usadas para gerar as anotações.")
                    if st.button("Executar OCR separado por campo", type="primary", key="ocr_fieldwise"):
                        with st.spinner("Executando OCR nos campos do documento original, global e regional..."):
                            imagens_campos = [("Original", res["original"]), ("Tratamento global", res["global"]), ("Tratamento regional", res["final"])]
                            avaliacoes = {}
                            resumo_campos = []
                            for nome_img, imagem_img in imagens_campos:
                                linhas_campos = avaliar_ocr_por_campos(imagem_img, campos_ref, largura_base, altura_base)
                                avaliacoes[nome_img] = linhas_campos
                                resumo_campos.append({"Versão": nome_img,
                                    "CER médio": round(float(np.mean([x["CER"] for x in linhas_campos])) if linhas_campos else 0.0, 4),
                                    "WER médio": round(float(np.mean([x["WER"] for x in linhas_campos])) if linhas_campos else 0.0, 4),
                                    "Campos avaliados": len(linhas_campos),
                                    "Campos com OCR vazio": sum(not x["OCR"].strip() for x in linhas_campos)})
                            st.session_state["ocr_fieldwise_result"] = {"tipo_documento": tipo_ref, "arquivo_json": json_referencia.name,
                                "resumo": resumo_campos, "campos": avaliacoes, "imagem": upload.name}
                    resultado_campos = st.session_state.get("ocr_fieldwise_result")
                    if resultado_campos and resultado_campos.get("imagem") == upload.name and resultado_campos.get("arquivo_json") == json_referencia.name:
                        st.write("**Resumo por versão**")
                        st.dataframe(resultado_campos["resumo"], width="stretch", hide_index=True)
                        for nome_img, linhas_img in resultado_campos["campos"].items():
                            with st.expander(f"Detalhamento — {nome_img}"):
                                st.dataframe(linhas_img, width="stretch", hide_index=True)
                        st.download_button("Baixar avaliação por campos (.json)", json.dumps(resultado_campos, ensure_ascii=False, indent=2),
                            file_name="avaliacao_ocr_por_campos.json", mime="application/json", key="download_ocr_fields")
                else:
                    st.warning("O JSON foi lido, mas não contém campos com texto e bbox válidos.")
            except Exception as e:
                st.error(f"Não foi possível ler o JSON de referência: {type(e).__name__}: {e}")
        if referencia_usuario.strip():
            if st.button("Comparar CER/WER: original × global × regional",key="compare_ocr_metrics"):
                with st.spinner("Executando OCR nas três versões para calcular CER/WER..."):
                    imagens_comp=[("Original",res["original"]),("Tratamento global",res["global"]),("Tratamento regional",res["final"])]
                    linhas=[]; textos_comp={}
                    for nome_comp,imagem_comp in imagens_comp:
                        texto_comp,conf_comp,erro_comp=ocr_confianca(imagem_comp,6)
                        textos_comp[nome_comp]=texto_comp
                        linhas.append({"Versão":nome_comp,"CER":round(cer(referencia_usuario,texto_comp),4),"WER":round(wer(referencia_usuario,texto_comp),4),"Confiança OCR":round(conf_comp,2),"Caracteres reconhecidos":len(texto_comp),"Aviso":erro_comp})
                    st.session_state["ocr_comparison_result"]={"linhas":linhas,"textos":textos_comp,"ground_truth":referencia_usuario,"arquivo":upload.name}
            comp_ocr=st.session_state.get("ocr_comparison_result")
            if comp_ocr and comp_ocr.get("arquivo")==upload.name:
                st.dataframe(comp_ocr["linhas"],width="stretch",hide_index=True)
                melhor=min(comp_ocr["linhas"],key=lambda x:x["CER"]+x["WER"])
                st.info(f"Menor soma CER+WER nesta execução: {melhor['Versão']}. CER/WER menores indicam melhor correspondência com a transcrição informada.")
                with st.expander("Textos reconhecidos em cada versão"):
                    for nome_txt,valor_txt in comp_ocr["textos"].items(): st.text_area(nome_txt,value=valor_txt,height=100,disabled=True,key="ocr_text_"+nome_txt.replace(" ","_"))
                st.download_button("Baixar resultados CER/WER (.json)",json.dumps(comp_ocr,ensure_ascii=False,indent=2),file_name="metricas_cer_wer.json",mime="application/json",key="download_cer_wer")
                linhas_relatorio=[
                    "RESULTADOS OBTIDOS",
                    f"Documento avaliado: {upload.name}.",
                    "Foram comparadas três condições: imagem original degradada, tratamento global e tratamento regional.",
                    "",
                    "ANÁLISE DAS MÉTRICAS",
                    "CER e WER foram calculados usando a transcrição informada pelo usuário. Valores menores indicam maior proximidade com o texto de referência.",
                ]
                for linha in comp_ocr["linhas"]:
                    linhas_relatorio.append(f"{linha['Versão']}: CER={linha['CER']:.4f}; WER={linha['WER']:.4f}; confiança OCR={linha['Confiança OCR']:.2f}.")
                linhas_relatorio += [
                    "",
                    "TESTES DE FALHA, SEGURANÇA OU CENÁRIOS ADVERSOS",
                    "Verificar páginas com manchas extensas, baixo contraste, texto muito próximo de bordas, borramento, ruído e ausência de regiões detectadas. Conferir visualmente se letras, números, assinaturas e linhas do formulário foram alterados.",
                    "A transcrição de referência é utilizada exclusivamente na avaliação; não participa da segmentação, seleção ou restauração.",
                    "",
                    "LIMITAÇÕES IDENTIFICADAS",
                    "O OCR depende da instalação dos pacotes RapidOCR e ONNX Runtime e do modelo de idioma selecionado. CER/WER dependem da qualidade e da correspondência exata da transcrição de referência. A máscara prevista pelo detector pode omitir degradações ou marcar conteúdo legítimo.",
                    "",
                    "DISCUSSÃO CRÍTICA DOS RESULTADOS",
                    "A restauração só deve ser considerada vantajosa quando reduzir CER/WER sem apagar informações relevantes. Uma melhora visual isolada ou aumento da confiança do OCR não comprova maior fidelidade documental. O original deve ser preservado e a saída tratada deve ser considerada derivada.",
                ]
                relatorio_poc="\n".join(linhas_relatorio)
                (APP_DIR/"relatorio_avaliacao_ocr.txt").write_text(relatorio_poc,encoding="utf-8")
                st.download_button("Baixar relatório de avaliação (.txt)",relatorio_poc,file_name="relatorio_avaliacao_ocr.txt",mime="text/plain",key="download_ocr_report")
        else:
            st.info("Insira a transcrição correta acima para habilitar CER/WER. Sem ground truth, não é possível afirmar quantitativamente qual restauração melhorou o OCR.")

        boxes=cv2.cvtColor(res["original"],cv2.COLOR_GRAY2RGB)
        for r in res["regions"]:
            x0,y0,x1,y1=r["bbox"]
            cv2.rectangle(boxes,(x0,y0),(x1,y1),(255,45,45),max(2,round(min(boxes.shape[:2])/500)))
            cv2.rectangle(boxes,(x0,max(0,y0-24)),(min(boxes.shape[1]-1,x0+110),y0),(255,45,45),-1)
            cv2.putText(boxes,str(r["id"]),(x0+4,max(15,y0-7)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)

        st.subheader("Resultado da restauração")
        st.caption("Clique em qualquer imagem para abri-la em visualização ampliada.")
        a,b,c=st.columns(3, gap="large")
        a.image(res["original"],caption="1 · Original degradado",width="stretch")
        b.image(res["global"],caption="2 · Tratamento global",width="stretch")
        c.image(res["final"],caption="3 · Tratamento regional",width="stretch")
        st.subheader("Regiões identificadas pela IA")
        st.caption("Como no Pipeline completo, a máscara prevista é sobreposta ao documento e as degradações previstas aparecem em vermelho. A máscara OCR é separada e não define as regiões de degradação.")
        col_orig, col_overlay, col_boxes = st.columns(3, gap="medium")
        col_orig.image(res["original"], caption="Documento de entrada", width="stretch")
        col_overlay.image(res["mascara_visual"], caption="Máscara prevista sobre o documento (vermelho)", width="stretch")
        col_boxes.image(boxes, caption=f"Caixas das regiões previstas: {len(res['regions'])}", width="stretch")
        with st.expander("Inspecionar máscara binária, confiança e máscara de texto", expanded=False):
            col_a, col_b, col_c = st.columns(3)
            col_a.image(res["mask"], caption="Máscara binária prevista de degradações", width="stretch")
            col_b.image(res["prob"], caption="Mapa de probabilidade previsto pelo detector", width="stretch")
            texto_vis = np.zeros_like(res["original"], dtype=np.uint8)
            for bx in res["text_boxes"]:
                tx0,ty0,tx1,ty1 = bx[:4]
                cv2.rectangle(texto_vis,(tx0,ty0),(tx1,ty1),255,-1)
            col_c.image(texto_vis, caption="Máscara OCR de texto (somente diagnóstico/proteção)", width="stretch")
        diagnostico_detector = next((n.get("diagnostico", {}) for n in res["graph"]["nodes"] if n.get("id") == "detector"), {})
        fracao_marcada = diagnostico_detector.get("fracao_pixels_marcados")
        if fracao_marcada is not None and fracao_marcada > 0.45:
            st.error(f"O detector marcou {fracao_marcada:.1%} da página como degradada. Isso indica uma previsão global inadequada; confira as máscaras de treino e refaça o treinamento com o dataset corrigido.")
        if not res["regions"]:
            st.warning("Nenhuma região passou pelos critérios de detecção nesta imagem. O mapa de probabilidade está disponível abaixo para inspeção.")
        else:
            cols=st.columns(2, gap="medium")
            for idx,r in enumerate(res["regions"]):
                x0,y0,x1,y1=[int(v) for v in r["bbox"]]
                crop_original=res["original"][y0:y1,x0:x1]
                crop_final=res["final"][y0:y1,x0:x1]
                with cols[idx%2]:
                    with st.container(border=True):
                        st.markdown(f"**Região {idx+1} · {r['id']}**")
                        st.caption(f"Classe: {r.get('classe','candidata')} · Probabilidade: {r.get('probabilidade_media','—')}")
                        ca,cb=st.columns(2)
                        ca.image(crop_original,caption="Antes",width="stretch")
                        cb.image(crop_final,caption="Depois",width="stretch")
                        st.write(f"**Tratamento:** {r.get('tratamento','não aplicado')}")
                        st.caption(f"Caixa: ({x0}, {y0}) – ({x1}, {y1})")

        with st.expander("Inspecionar máscara e mapa de confiança", expanded=False):
            d,e=st.columns(2)
            d.image(np.clip(res["prob"]*255,0,255).astype(np.uint8),caption="Probabilidade prevista pelo detector",width="stretch")
            e.image(res["mask"],caption="Máscara regional prevista",width="stretch")

        with st.expander("Grafo interativo de transformações", expanded=True):
            st.caption("Siga o fluxo da esquerda para a direita. Selecione uma etapa para consultar o que aconteceu nela.")
            st.graphviz_chart("digraph G { graph [rankdir=LR, bgcolor='transparent', nodesep=0.35, ranksep=0.5]; node [shape=box, style='rounded,filled', fillcolor='#eef4ff', color='#7b9acc', fontname='Arial', fontsize=10, margin='0.16,0.10']; edge [color='#64748b', arrowsize=0.7]; entrada [label='1. Documento degradado']; ocr [label='2. OCR / proteção do texto']; detector [label='3. Detector neural']; caixas [label='4. Máscara e bounding boxes']; seletor [label='5. Seletor de tratamento']; fusao [label='6. Fusão regional']; saida [label='7. Documento restaurado', fillcolor='#e5f6eb']; entrada -> ocr -> detector -> caixas -> seletor -> fusao -> saida; }")
            ids=[n["id"] for n in res["graph"]["nodes"]]
            selected=st.selectbox("Inspecionar etapa",ids,key="restore_graph_node")
            st.json(next(n for n in res["graph"]["nodes"] if n["id"]==selected))

        with st.expander("Detalhes das regiões", expanded=False):
            st.dataframe([{"ID":r["id"],"Bounding box":str(r["bbox"]),"Área (px)":r["area_pixels"],"Probabilidade":r.get("probabilidade_media"),"Tratamento":r.get("tratamento","não aplicado"),"Classe":r.get("classe")} for r in res["regions"]],width="stretch",hide_index=True)
        st.download_button("Baixar grafo JSON",json.dumps(res["graph"],ensure_ascii=False,indent=2).encode(),file_name="grafo_transformacoes.json",mime="application/json")
        buf=io.BytesIO(); Image.fromarray(res["final"]).save(buf,format="PNG")
        st.download_button("Baixar imagem restaurada",buf.getvalue(),file_name="documento_restaurado.png",mime="image/png")

st.caption("PoC experimental: preserve sempre o original. A restauração pode apagar ou alterar traços; caixas e classes precisam de validação visual.")
