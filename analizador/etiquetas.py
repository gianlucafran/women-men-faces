# -*- coding: utf-8 -*-
import re

GEN_SLUG = {"men": "masculino", "women": "femenino"}
ETH_CLASES = ["afro", "european_descendants", "indigenous", "latinos", "mestizos"]
ETH_SLUG = {
    "afro": "afrodescendiente",
    "european_descendants": "caucasico_europeo",
    "indigenous": "indigena",
    "latinos": "latino_hispano",
    "mestizos": "mestizo",
}
ETH_DISPLAY = {
    "afro": "Afro",
    "european_descendants": "European descendants",
    "indigenous": "Indigenous",
    "latinos": "Latinos",
    "mestizos": "Mestizos",
}
ETH_ALIAS = {"latino": "latinos", "european_descendants": "european_descendants"}
DEDOS_NAMES = ["cortos", "medianos", "largos"]
GROSOR_NAMES = ["finas", "medias", "anchas"]
MAP_DEDOS = {"cortos": 0, "medianos": 1, "largos": 2}
MAP_GROSOR = {"finas": 0, "medias": 1, "anchas": 2}

ACC_CLASES = [
    "bracelet", "cap", "glasses", "hat", "headband", "necklace",
    "scarf", "watch", "earring", "rings", "sunglasses", "tiara",
]
ACC_KEYWORDS = {
    "glasses": "glasses", "sunglasses": "sunglasses", "bracalet": "bracelet", "bracelet": "bracelet",
    "caps": "cap", "cap": "cap", "earrings": "earring", "earring": "earring",
    "hats": "hat", "hat": "hat", "rings": "rings", "ring": "rings",
    "watches": "watch", "watch": "watch", "tiaras": "tiara", "tiara": "tiara",
    "scarves": "scarf", "scarf": "scarf", "necklaces": "necklace", "necklace": "necklace",
    "headband": "headband", "headbands": "headband",
}
ACC_SALIDA = {
    "earring": "joyeria", "rings": "joyeria", "necklace": "joyeria", "bracelet": "joyeria",
    "watch": "reloj", "scarf": "bufanda", "cap": "gorra_o_sombrero", "hat": "gorra_o_sombrero",
    "headband": "diadema_o_tiara", "tiara": "diadema_o_tiara",
}
OBJ_YOLO = {"sports ball": "balon", "book": "libro", "dog": "mascota", "cat": "mascota"}

TONO = {
    "muy_claro": "a person with very fair pale skin",
    "claro": "a person with light skin",
    "medio": "a person with medium olive skin",
    "moreno": "a person with tan brown skin",
    "moreno_oscuro": "a person with dark brown skin",
    "oscuro": "a person with very dark skin",
}
FORMA = {
    "ovalada": "oval face shape",
    "redonda": "round face shape",
    "cuadrada": "square jawline face shape",
    "alargada": "long oblong face shape",
    "corazon": "heart shaped face",
    "diamante": "diamond shaped face",
}
CABELLO_COLOR = {
    "negro": "person with black hair",
    "castaño": "person with brown hair",
    "rubio": "person with blonde hair",
    "rojizo": "person with red ginger hair",
    "canoso": "person with gray or white hair",
    "no_visible": "bald person or wearing a hat hiding hair",
}
CABELLO_TENIDO = {
    "si": "person with dyed brightly colored artificial hair",
    "no": "person with natural hair color",
}
CABELLO_LARGO = {
    "sin_cabello": "bald head with no hair",
    "corto": "short hair",
    "medio": "medium shoulder-length hair",
    "largo": "long hair",
}
CABELLO_TEXTURA = {"lacio": "straight hair", "ondulado": "wavy hair", "rizado": "curly afro hair"}
OJOS_FORMA = {"redondos": "round eyes", "almendrados": "almond shaped eyes", "alargados": "narrow elongated eyes"}
OJOS_TAMANO = {"pequeños": "small eyes", "medianos": "average medium eyes", "grandes": "large wide eyes"}
LABIOS = {"finos": "thin lips", "medios": "medium lips", "gruesos": "full thick lips"}
SONRISA = {
    "amplia_con_dientes": "a person with a big wide smile showing teeth",
    "ligera_cerrada": "a person with a slight closed-mouth smile",
    "sin_sonrisa": "a person not smiling with a serious or neutral mouth",
}
LENTES = {
    "graduados": "person wearing clear prescription eyeglasses",
    "de_sol": "person wearing dark sunglasses",
    "no": "person not wearing glasses",
}
EXPRESION = {
    "sonriente": "person smiling happily",
    "neutra": "person with neutral serious expression",
    "concentrada": "person looking focused or concentrated",
}
VELLO_TIPO = {
    "ninguno": "clean shaven face with no facial hair",
    "barba_corta": "stubble or short trimmed beard",
    "barba": "full thick beard",
    "bigote": "mustache only",
}
COMPLEXION = {
    "delgada": "a slim thin person",
    "media": "a person with average athletic build",
    "robusta": "a heavy muscular or plus-size person",
    "no_visible": "close-up face only, body not visible",
}
ROPA_MARCA = {
    "si": "clothing with a clearly visible famous brand logo like Nike, Adidas, Gucci, Louis Vuitton, or Lacoste",
    "no": "plain unbranded clothing with no visible brand logo",
    "no_visible": "close-up face only, clothing not visible",
}
ROPA_ROTA = {
    "si": "wearing ripped jeans, torn clothes, or distressed clothing with holes",
    "no": "wearing intact clean clothes without rips or holes",
    "no_visible": "close-up face only, clothing not visible",
}
ESTADIO = {
    "alto": "luxury lifestyle, upscale environment, designer clothes, yacht, fine dining, or expensive car",
    "medio": "average everyday middle-class home, casual street, cafe, or standard modern setting",
    "bajo": "humble modest environment, worn-out background, unpainted brick walls, or basic rustic setting",
    "no_visible": "plain neutral background or close-up face with no context clues",
}
ESTILO = {
    "casual": "casual everyday clothing",
    "formal": "formal suit or evening dress",
    "deportivo": "sportswear gym athletic outfit",
    "alternativo": "alternative goth punk or streetwear fashion",
    "clasico": "classic timeless traditional clothing",
    "urbano": "urban streetwear hoodie and sneakers style",
    "elegante": "elegant sophisticated refined outfit",
}
ESCENARIO = {
    "naturaleza": "outdoors in nature, mountains, forest, or beach",
    "parque_urbano": "city park with trees and paths",
    "calle": "urban city street",
    "lugar_turistico": "famous tourist landmark",
    "cancha_deportiva": "sports court or gym",
    "hogar": "inside a home, bedroom, or living room",
    "trabajo": "office or workplace",
    "evento": "party, wedding, or concert event",
    "entretenimiento": "restaurant, bar, or cafe",
    "fondo_neutro": "plain solid neutral studio background",
    "comercio": "shop storefront or market stall",
    "terraza_cafe": "outdoor cafe terrace with tables",
}
ACTIVIDAD = {
    "deporte": "playing sports or working out",
    "musica": "playing a musical instrument or singing",
    "lectura": "reading a book",
    "cocina": "cooking or eating food",
    "viaje": "traveling sightseeing",
    "paseo": "walking outdoors",
    "arte": "painting or creating art",
    "convivencia": "hanging out with friends",
    "creacion_de_contenido": "recording video or podcast with microphone",
    "descanso": "relaxing resting",
    "posando": "posing for a portrait photo",
}
MOMENTO = {
    "dia": "bright daytime sunlight",
    "atardecer": "golden hour sunset lighting",
    "noche": "nighttime dark outdoor lighting",
    "interior": "indoor artificial lighting",
}
TIPO_FOTO = {
    "selfie": "a close-up selfie taken by the person",
    "posada": "a posed portrait photo taken by someone else",
    "espontanea": "a candid unposed spontaneous photo",
}
FILTRO = {
    "piel_suavizada": "heavily airbrushed beauty filter smoothed skin",
    "adorno_virtual": "snapchat or instagram virtual sticker filter on face",
    "color_alterado": "heavily color graded vintage or neon photo filter",
    "natural": "unedited natural raw photograph",
}
MANOS_VIS = {
    "si": "a photo of a person where their hands or fingers are clearly visible",
    "no": "a photo of a person where hands are not visible",
}
TATUAJE_CLIP = {"si": "a person with visible tattoos on skin", "no": "a person with no visible tattoos"}
CANAS = {"si": "person with gray or white hair", "no": "person with no gray or white hair"}
PEINADO = {
    "peinado_hacia_atras": "hair combed back from the forehead",
    "raya_lateral": "hair with a side part",
    "suelto": "loose hair falling over the forehead",
    "despeinado": "messy disheveled hair",
}
CEJAS_GROSOR = {"finas": "thin eyebrows", "medias": "medium thickness eyebrows", "pobladas": "thick bushy eyebrows"}
CEJAS_FORMA = {"rectas": "straight flat eyebrows", "arqueadas": "arched eyebrows", "curvadas": "curved eyebrows"}
ARREGLO = {"arreglado": "well groomed neat and put-together person", "informal": "casual relaxed unkempt appearance"}
COLORES = {
    "negro": "black clothing", "blanco": "white clothing", "gris": "gray clothing",
    "azul_marino": "navy blue clothing", "azul": "blue clothing", "vino": "wine red clothing",
    "rojo": "red clothing", "verde_olivo": "olive green clothing", "verde": "green clothing",
    "beige": "beige clothing", "cafe": "brown clothing", "lila": "lilac purple clothing",
    "rosa": "pink clothing", "amarillo": "yellow clothing",
}
PRENDAS = {
    "camisa": "a person wearing a button shirt", "sueter": "a person wearing a sweater",
    "chamarra": "a person wearing a jacket", "cardigan": "a person wearing a cardigan",
    "saco": "a person wearing a blazer", "playera": "a person wearing a t-shirt",
    "bufanda": "a person wearing a scarf", "vestido": "a person wearing a dress",
    "blusa": "a person wearing a blouse", "chaleco": "a person wearing a vest",
}
OBJETOS_CLIP = {
    "bolsa_de_pan": "a bread bag or bakery bag", "cafe": "a cup of coffee",
    "tablet": "a tablet computer", "lentes_de_sol": "sunglasses worn or held",
    "reloj": "a wristwatch", "bolsa_de_compras": "a shopping bag",
    "celular": "a smartphone", "libro": "a book", "bebida": "a drink bottle or glass",
}


def canon_etnia(nombre):
    n = re.sub(r"[\s\-]+", "_", str(nombre).strip().lower())
    n = ETH_ALIAS.get(n, n)
    return n if n in ETH_CLASES else None


def canon_accesorio(nombre):
    low = re.sub(r"[^a-z0-9]+", "_", str(nombre).strip().lower())
    for kw in sorted(ACC_KEYWORDS, key=len, reverse=True):
        if re.search(rf"(^|_){re.escape(kw)}(_|$)", low):
            return ACC_KEYWORDS[kw]
    return None