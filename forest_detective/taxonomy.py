"""Hierarchical biological category + extensible zero-shot taxonomy catalog.

Supports two-stage wildlife recognition:
1. Biological category prediction (Birds, Mammals, Reptiles, Amphibians, Insects,
   Other biological organisms, Background and non-biological objects).
2. Zero-shot species candidate scoring using BioCLIP text embeddings over
   common names, scientific names, and taxonomic descriptions, strictly
   distinguishing reference-confirmed species from tentative zero-shot hints.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CAT_BIRDS = "Birds"
CAT_MAMMALS = "Mammals"
CAT_REPTILES = "Reptiles"
CAT_AMPHIBIANS = "Amphibians"
CAT_INSECTS = "Insects"
CAT_OTHER_BIO = "Other biological organisms"
CAT_NON_BIO = "Background and non-biological objects"

BIOLOGICAL_CATEGORIES: tuple[str, ...] = (
    CAT_BIRDS,
    CAT_MAMMALS,
    CAT_REPTILES,
    CAT_AMPHIBIANS,
    CAT_INSECTS,
    CAT_OTHER_BIO,
    CAT_NON_BIO,
)

TAXON_TO_CATEGORY: dict[str, str] = {
    "bird": CAT_BIRDS,
    "birds": CAT_BIRDS,
    "aves": CAT_BIRDS,
    "avian": CAT_BIRDS,
    "mammal": CAT_MAMMALS,
    "mammals": CAT_MAMMALS,
    "mammalia": CAT_MAMMALS,
    "reptile": CAT_REPTILES,
    "reptiles": CAT_REPTILES,
    "reptilia": CAT_REPTILES,
    "amphibian": CAT_AMPHIBIANS,
    "amphibians": CAT_AMPHIBIANS,
    "amphibia": CAT_AMPHIBIANS,
    "insect": CAT_INSECTS,
    "insects": CAT_INSECTS,
    "insecta": CAT_INSECTS,
    "arachnid": CAT_OTHER_BIO,
    "mollusk": CAT_OTHER_BIO,
    "fungus": CAT_OTHER_BIO,
    "other": CAT_OTHER_BIO,
    "noise": CAT_NON_BIO,
    "background": CAT_NON_BIO,
    "non_biological": CAT_NON_BIO,
}

GENUS_TO_FAMILY: dict[str, str] = {
    "Panthera": "Felidae",
    "Lynx": "Felidae",
    "Felis": "Felidae",
    "Canis": "Canidae",
    "Cuon": "Canidae",
    "Vulpes": "Canidae",
    "Odocoileus": "Cervidae",
    "Rusa": "Cervidae",
    "Axis": "Cervidae",
    "Muntiacus": "Cervidae",
    "Bos": "Bovidae",
    "Nilgiritragus": "Bovidae",
    "Elephas": "Elephantidae",
    "Melursus": "Ursidae",
    "Sus": "Suidae",
    "Ratufa": "Sciuridae",
    "Macaca": "Cercopithecidae",
    "Semnopithecus": "Cercopithecidae",
    "Viverricula": "Viverridae",
    "Martes": "Mustelidae",
    "Mephitis": "Mephitidae",
    "Procyon": "Procyonidae",
    "Didelphis": "Didelphidae",
    "Sylvilagus": "Leporidae",
    "Manis": "Manidae",
    "Eumyias": "Muscicapidae",
    "Ficedula": "Muscicapidae",
    "Sholicola": "Muscicapidae",
    "Copsychus": "Muscicapidae",
    "Myophonus": "Muscicapidae",
    "Pavo": "Phasianidae",
    "Montecincla": "Leiothrichidae",
    "Psilopogon": "Megalaimidae",
    "Anthus": "Motacillidae",
    "Columba": "Columbidae",
    "Harpactes": "Trogonidae",
    "Buceros": "Bucerotidae",
    "Athene": "Strigidae",
    "Halcyon": "Alcedinidae",
    "Ophiophagus": "Elapidae",
    "Varanus": "Varanidae",
    "Calotes": "Agamidae",
    "Hoplobatrachus": "Dicroglossidae",
    "Raorchestes": "Rhacophoridae",
    "Rhacophorus": "Rhacophoridae",
    "Nasikabatrachus": "Nasikabatrachidae",
    "Duttaphrynus": "Bufonidae",
    "Lithobates": "Ranidae",
    "Dendrobates": "Dendrobatidae",
    "Ambystoma": "Ambystomatidae",
    "Salamandra": "Salamandridae",
    "Rhinoceros": "Rhinocerotidae",
    "Loxodonta": "Elephantidae",
    "Giraffa": "Giraffidae",
    "Equus": "Equidae",
    "Hippopotamus": "Hippopotamidae",
    "Acinonyx": "Felidae",
    "Neofelis": "Felidae",
    "Puma": "Felidae",
    "Ursus": "Ursidae",
    "Ailuropoda": "Ursidae",
    "Ailurus": "Ailuridae",
    "Crocuta": "Hyaenidae",
    "Hyaena": "Hyaenidae",
    "Herpestes": "Herpestidae",
    "Lutra": "Mustelidae",
    "Mellivora": "Mustelidae",
    "Macropus": "Macropodidae",
    "Phascolarctos": "Phascolarctidae",
    "Camelus": "Camelidae",
    "Bos grunniens": "Bovidae",
    "Alces": "Cervidae",
    "Cervus": "Cervidae",
    "Crocodylus": "Crocodylidae",
    "Gavialis": "Gavialidae",
    "Python": "Pythonidae",
    "Naja": "Elapidae",
    "Daboia": "Viperidae",
    "Chamaeleo": "Chamaeleonidae",
    "Varanus komodoensis": "Varanidae",
    "Chelonia": "Cheloniidae",
    "Geochelone": "Testudinidae",
    "Haliaeetus": "Accipitridae",
    "Aquila": "Accipitridae",
    "Tyto": "Tytonidae",
    "Bubo": "Strigidae",
    "Antigone": "Gruidae",
    "Phoenicopterus": "Phoenicopteridae",
    "Mycteria": "Ciconiidae",
    "Corvus": "Corvidae",
    "Upupa": "Upupidae",
    "Spheniscus": "Spheniscidae",
    "Aptenodytes": "Spheniscidae",
    "Struthio": "Struthionidae",
    "Psittacula": "Psittaculidae",
    "Papilio": "Papilionidae",
    "Attacus": "Saturniidae",
    "Danaus": "Nymphalidae",
    "Apis": "Apidae",
    "Mantis": "Mantidae",
    "Lucanus": "Lucanidae",
}


def infer_family_genus(scientific_name: str | None) -> tuple[str, str]:
    """Extract (family, genus) from binomial scientific name using GENUS_TO_FAMILY lookup."""
    if not scientific_name or not str(scientific_name).strip():
        return "", ""
    parts = str(scientific_name).strip().split()
    genus = parts[0].strip(",()")
    return GENUS_TO_FAMILY.get(genus, ""), genus

CATEGORY_PROMPTS: dict[str, list[str]] = {
    CAT_BIRDS: [
        "a wildlife photograph of a wild bird with feathers and beak",
        "a bird perched on a branch or foraging on the ground Aves",
        "a camera trap photo of a wild bird",
    ],
    CAT_MAMMALS: [
        "a wildlife photograph of a wild mammal with fur or hooves",
        "a camera trap photo of a wild quadruped mammal",
        "a photograph of a mammal Mammalia",
    ],
    CAT_REPTILES: [
        "a wildlife photograph of a reptile lizard snake or turtle Reptilia",
        "a close-up or trail photo of a wild snake or lizard with scales",
    ],
    CAT_AMPHIBIANS: [
        "a wildlife photograph of an amphibian frog toad or salamander Amphibia",
        "a photo of a wild tree frog or bush frog on leaves or bark",
    ],
    CAT_INSECTS: [
        "a macro or wildlife photo of an insect butterfly moth beetle or bee Insecta",
        "an arthropod insect with antennae and six legs in nature",
    ],
    CAT_OTHER_BIO: [
        "a wildlife photo of a spider crab snail or other wild biological organism",
        "a wild invertebrate organism other than bird mammal reptile amphibian or insect",
    ],
    CAT_NON_BIO: [
        "an empty forest trail ground grass bushes leaves or trees with no animal",
        "a non-biological man-made object vehicle car tripod backpack building or sign",
        "blank scenery or camera trap vegetation false trigger without wildlife",
    ],
}

# Extensible wildlife catalog beyond the small labelled image reference library.
DEFAULT_CATALOG_ENTRIES: list[dict[str, str]] = [
    # Birds (Nilgiris / Western Ghats & camera-trap birds)
    {"species_id": "nilgiri_flycatcher", "common_name": "Nilgiri Flycatcher", "scientific_name": "Eumyias albicaudatus", "taxon": "bird", "description": "small blue indigo-slate flycatcher songbird perched on twig with pale belly and black lores"},
    {"species_id": "nilgiri_laughingthrush", "common_name": "Nilgiri Laughingthrush", "scientific_name": "Montecincla cachinnans", "taxon": "bird", "description": "rufous-bellied babbler bird with white supercilium and black throat"},
    {"species_id": "malabar_whistling_thrush", "common_name": "Malabar Whistling Thrush", "scientific_name": "Myophonus horsfieldii", "taxon": "bird", "description": "large glossy blue-black thrush bird with bright cobalt shoulder patches"},
    {"species_id": "white_cheeked_barbet", "common_name": "White-cheeked Barbet", "scientific_name": "Psilopogon viridis", "taxon": "bird", "description": "bright green fruit-eating barbet bird with brown head and white cheek stripe"},
    {"species_id": "indian_peafowl", "common_name": "Indian Peafowl", "scientific_name": "Pavo cristatus", "taxon": "bird", "description": "large iridescent blue pheasant peacock bird with crest and long spotted train"},
    {"species_id": "nilgiri_pipit", "common_name": "Nilgiri Pipit", "scientific_name": "Anthus nilghiriensis", "taxon": "bird", "description": "streaked brown grassland pipit bird"},
    {"species_id": "nilgiri_wood_pigeon", "common_name": "Nilgiri Wood Pigeon", "scientific_name": "Columba elphinstonii", "taxon": "bird", "description": "large forest pigeon with black-and-white checkered neck collar"},
    {"species_id": "malabar_trogon", "common_name": "Malabar Trogon", "scientific_name": "Harpactes fasciatus", "taxon": "bird", "description": "forest bird with crimson belly and black head"},
    {"species_id": "indian_robin", "common_name": "Indian Robin", "scientific_name": "Copsychus fulicatus", "taxon": "bird", "description": "small dark songbird with upright tail and rufous vent"},
    {"species_id": "great_hornbill", "common_name": "Great Hornbill", "scientific_name": "Buceros bicornis", "taxon": "bird", "description": "giant black-and-white forest bird with large yellow curved bill and casque"},
    {"species_id": "california_quail", "common_name": "California Quail", "scientific_name": "Callipepla californica", "taxon": "bird", "description": "ground-dwelling plump grey-brown bird with curved head plume"},
    {"species_id": "mourning_dove", "common_name": "Mourning Dove", "scientific_name": "Zenaida macroura", "taxon": "bird", "description": "slender sandy-brown ground dove bird"},
    # Mammals (Nilgiris / Western Ghats + Camera-Trap mammals)
    {"species_id": "nilgiri_tahr", "common_name": "Nilgiri Tahr", "scientific_name": "Nilgiritragus hylocrius", "taxon": "mammal", "description": "stocky dark-brown wild mountain goat ungulate with thick curved horns and pale saddle"},
    {"species_id": "gaur", "common_name": "Gaur", "scientific_name": "Bos gaurus", "taxon": "mammal", "description": "massive dark brown-black wild ox bison with white lower legs and curved horns"},
    {"species_id": "sambar", "common_name": "Sambar", "scientific_name": "Rusa unicolor", "taxon": "mammal", "description": "large brown tropical deer with coarse coat and antlers"},
    {"species_id": "leopard", "common_name": "Leopard", "scientific_name": "Panthera pardus", "taxon": "mammal", "description": "spotted tawny big cat feline predator with black rosettes"},
    {"species_id": "nilgiri_marten", "common_name": "Nilgiri Marten", "scientific_name": "Martes gwatkinsii", "taxon": "mammal", "description": "slender dark brown weasel-like carnivore with bright yellow-orange throat"},
    {"species_id": "asian_elephant", "common_name": "Asian Elephant", "scientific_name": "Elephas maximus", "taxon": "mammal", "description": "huge grey elephant mammal with long trunk and tusks"},
    {"species_id": "bengal_tiger", "common_name": "Bengal Tiger", "scientific_name": "Panthera tigris", "taxon": "mammal", "description": "large orange striped wild cat predator"},
    {"species_id": "sloth_bear", "common_name": "Sloth Bear", "scientific_name": "Melursus ursinus", "taxon": "mammal", "description": "shaggy black bear with pale snout and chest V-mark"},
    {"species_id": "dhole", "common_name": "Dhole", "scientific_name": "Cuon alpinus", "taxon": "mammal", "description": "reddish-brown Asiatic wild dog canid with bushy dark tail"},
    {"species_id": "bonnet_macaque", "common_name": "Bonnet Macaque", "scientific_name": "Macaca radiata", "taxon": "mammal", "description": "brown monkey primate with cap of hair and long tail"},
    {"species_id": "wild_boar", "common_name": "Wild Boar", "scientific_name": "Sus scrofa", "taxon": "mammal", "description": "bristly dark wild pig boar mammal"},
    {"species_id": "barking_deer", "common_name": "Indian Muntjac", "scientific_name": "Muntiacus muntjak", "taxon": "mammal", "description": "small reddish-brown barking deer"},
    {"species_id": "domestic_cat", "common_name": "Domestic / Wild Cat", "scientific_name": "Felis catus", "taxon": "mammal", "description": "small agile feline cat with pointed ears and long tail"},
    {"species_id": "bobcat", "common_name": "Bobcat", "scientific_name": "Lynx rufus", "taxon": "mammal", "description": "medium spotted wild cat lynx with ear tufts and bobbed tail"},
    {"species_id": "virginia_opossum", "common_name": "Virginia Opossum", "scientific_name": "Didelphis virginiana", "taxon": "mammal", "description": "grey-white marsupial mammal with pointed snout and naked tail"},
    {"species_id": "coyote", "common_name": "Coyote", "scientific_name": "Canis latrans", "taxon": "mammal", "description": "slender grey-tan wild canid dog with upright ears"},
    {"species_id": "rabbits_and_hares", "common_name": "Rabbits and Hares", "scientific_name": "Sylvilagus audubonii", "taxon": "mammal", "description": "small brown cottontail rabbit or hare with long ears"},
    {"species_id": "deer", "common_name": "Mule Deer", "scientific_name": "Odocoileus hemionus", "taxon": "mammal", "description": "brown deer with large ears and branched antlers"},
    {"species_id": "raccoon", "common_name": "Raccoon", "scientific_name": "Procyon lotor", "taxon": "mammal", "description": "grey mammal with black facial mask and ringed tail"},
    {"species_id": "striped_skunk", "common_name": "Striped Skunk", "scientific_name": "Mephitis mephitis", "taxon": "mammal", "description": "black mammal with prominent white stripes"},
    # Reptiles, Amphibians, Insects
    {"species_id": "indian_monitor", "common_name": "Bengal Monitor Lizard", "scientific_name": "Varanus bengalensis", "taxon": "reptile", "description": "large scaly grey-brown terrestrial monitor lizard"},
    {"species_id": "forest_calotes", "common_name": "Nilgiri Forest Lizard", "scientific_name": "Calotes nemoricola", "taxon": "reptile", "description": "green-brown arboreal agamid lizard with dorsal crest"},
    {"species_id": "king_cobra", "common_name": "King Cobra", "scientific_name": "Ophiophagus hannah", "taxon": "reptile", "description": "large banded forest snake reptile"},
    {"species_id": "nilgiri_bush_frog", "common_name": "Nilgiri Bush Frog", "scientific_name": "Raorchestes tinniens", "taxon": "amphibian", "description": "small brown-green montane bush frog amphibian on mossy branch or leaf"},
    {"species_id": "malabar_gliding_frog", "common_name": "Malabar Gliding Frog", "scientific_name": "Rhacophorus malabaricus", "taxon": "amphibian", "description": "bright green tree frog with webbed orange-red feet"},
    {"species_id": "atlas_moth", "common_name": "Atlas Moth", "scientific_name": "Attacus atlas", "taxon": "insect", "description": "huge patterned reddish-brown saturniid moth insect"},
    {"species_id": "blue_mormon", "common_name": "Blue Mormon Butterfly", "scientific_name": "Papilio polymnestor", "taxon": "insect", "description": "large black and pale-blue swallowtail butterfly insect"},
    {"species_id": "monarch_butterfly", "common_name": "Monarch Butterfly", "scientific_name": "Danaus plexippus", "taxon": "insect", "description": "orange and black veined butterfly insect"},
    {"species_id": "honey_bee", "common_name": "Honey Bee", "scientific_name": "Apis dorsata", "taxon": "insect", "description": "striped golden brown pollinating bee insect"},
    {"species_id": "praying_mantis", "common_name": "Praying Mantis", "scientific_name": "Mantis religiosa", "taxon": "insect", "description": "green elongated ambush insect with folded forelegs"},
    {"species_id": "stag_beetle", "common_name": "Stag Beetle", "scientific_name": "Lucanus cervus", "taxon": "insect", "description": "dark glossy beetle insect with antler-like mandibles"},
    {"species_id": "dragonfly", "common_name": "Dragonfly", "scientific_name": "Anax imperator", "taxon": "insect", "description": "winged dragonfly insect with long slender abdomen and large eyes"},
    # Amphibians (India, Western Ghats & Global)
    {"species_id": "purple_frog", "common_name": "Indian Purple Frog", "scientific_name": "Nasikabatrachus sahyadrensis", "taxon": "amphibian", "description": "bulbous dark purple-brown burrowing frog with stout limbs and small pointed pig-like snout"},
    {"species_id": "indian_bullfrog", "common_name": "Indian Bullfrog", "scientific_name": "Hoplobatrachus tigerinus", "taxon": "amphibian", "description": "large olive-green or yellow frog amphibian near water"},
    {"species_id": "common_asian_toad", "common_name": "Asian Common Toad", "scientific_name": "Duttaphrynus melanostictus", "taxon": "amphibian", "description": "warty brown terrestrial toad amphibian with parotoid glands"},
    {"species_id": "poison_dart_frog", "common_name": "Poison Dart Frog", "scientific_name": "Dendrobates tinctorius", "taxon": "amphibian", "description": "brightly colored rainforest dart frog amphibian"},
    {"species_id": "fire_salamander", "common_name": "Fire Salamander", "scientific_name": "Salamandra salamandra", "taxon": "amphibian", "description": "black glossy tailed salamander amphibian with yellow spots"},
    {"species_id": "axolotl", "common_name": "Axolotl Salamander", "scientific_name": "Ambystoma mexicanum", "taxon": "amphibian", "description": "aquatic salamander amphibian with feathery external gills"},
    # Reptiles (India & Global)
    {"species_id": "mugger_crocodile", "common_name": "Mugger Crocodile", "scientific_name": "Crocodylus palustris", "taxon": "reptile", "description": "large armored broad-snouted freshwater crocodile reptile"},
    {"species_id": "gharial", "common_name": "Gharial", "scientific_name": "Gavialis gangeticus", "taxon": "reptile", "description": "fish-eating crocodilian reptile with long thin snout"},
    {"species_id": "indian_rock_python", "common_name": "Indian Rock Python", "scientific_name": "Python molurus", "taxon": "reptile", "description": "thick patterned constrictor python snake reptile"},
    {"species_id": "russells_viper", "common_name": "Russell's Viper", "scientific_name": "Daboia russelii", "taxon": "reptile", "description": "venomous viper snake reptile with oval chain-linked dark spots"},
    {"species_id": "indian_chameleon", "common_name": "Indian Chameleon", "scientific_name": "Chamaeleo zeylanicus", "taxon": "reptile", "description": "green arboreal chameleon lizard with grasping feet and turret eyes"},
    {"species_id": "komodo_dragon", "common_name": "Komodo Dragon", "scientific_name": "Varanus komodoensis", "taxon": "reptile", "description": "giant heavy-bodied monitor lizard reptile"},
    {"species_id": "green_sea_turtle", "common_name": "Green Sea Turtle", "scientific_name": "Chelonia mydas", "taxon": "reptile", "description": "marine turtle reptile with broad olive-brown carapace and flippers"},
    {"species_id": "indian_star_tortoise", "common_name": "Indian Star Tortoise", "scientific_name": "Geochelone elegans", "taxon": "reptile", "description": "domed land tortoise reptile with yellow and black star-patterned shell"},
    # Broad Pan-Indian & Global Mammals
    {"species_id": "lion", "common_name": "Lion", "scientific_name": "Panthera leo", "taxon": "mammal", "description": "tawny social big cat predator mammal; males have dark mane"},
    {"species_id": "cheetah", "common_name": "Cheetah", "scientific_name": "Acinonyx jubatus", "taxon": "mammal", "description": "slender fast spotted cat with black tear stripes from eyes"},
    {"species_id": "jaguar", "common_name": "Jaguar", "scientific_name": "Panthera onca", "taxon": "mammal", "description": "stocky spotted neotropical big cat predator with rosettes enclosing spots"},
    {"species_id": "snow_leopard", "common_name": "Snow Leopard", "scientific_name": "Panthera uncia", "taxon": "mammal", "description": "pale smoky-grey mountain big cat with thick furry tail and rosettes"},
    {"species_id": "clouded_leopard", "common_name": "Clouded Leopard", "scientific_name": "Neofelis nebulosa", "taxon": "mammal", "description": "arboreal wild cat with large cloud-shaped dark blotches and long tail"},
    {"species_id": "cougar", "common_name": "Cougar / Mountain Lion", "scientific_name": "Puma concolor", "taxon": "mammal", "description": "unspotted tawny-brown wild cat predator puma"},
    {"species_id": "indian_rhinoceros", "common_name": "One-horned Rhinoceros", "scientific_name": "Rhinoceros unicornis", "taxon": "mammal", "description": "massive grey armor-plated rhinoceros mammal with single nasal horn"},
    {"species_id": "african_elephant", "common_name": "African Elephant", "scientific_name": "Loxodonta africana", "taxon": "mammal", "description": "huge grey savannah elephant mammal with very large fan-like ears and trunk"},
    {"species_id": "giraffe", "common_name": "Giraffe", "scientific_name": "Giraffa camelopardalis", "taxon": "mammal", "description": "tall spotted mammal with extremely long neck and legs"},
    {"species_id": "plains_zebra", "common_name": "Plains Zebra", "scientific_name": "Equus quagga", "taxon": "mammal", "description": "horse-like African mammal covered in bold black and white stripes"},
    {"species_id": "hippopotamus", "common_name": "Hippopotamus", "scientific_name": "Hippopotamus amphibius", "taxon": "mammal", "description": "huge barrel-shaped semi-aquatic mammal with massive jaws"},
    {"species_id": "red_panda", "common_name": "Red Panda", "scientific_name": "Ailurus fulgens", "taxon": "mammal", "description": "chestnut-red arboreal mammal with white facial markings and ringed bushy tail"},
    {"species_id": "giant_panda", "common_name": "Giant Panda", "scientific_name": "Ailuropoda melanoleuca", "taxon": "mammal", "description": "black-and-white bear mammal eating bamboo"},
    {"species_id": "brown_bear", "common_name": "Brown / Grizzly Bear", "scientific_name": "Ursus arctos", "taxon": "mammal", "description": "large heavy brown bear mammal with shoulder hump"},
    {"species_id": "grey_wolf", "common_name": "Grey Wolf", "scientific_name": "Canis lupus", "taxon": "mammal", "description": "large wild pack canid predator with thick fur and bushy tail"},
    {"species_id": "golden_jackal", "common_name": "Golden Jackal", "scientific_name": "Canis aureus", "taxon": "mammal", "description": "slender golden-grey wild canid dog in scrub and grasslands"},
    {"species_id": "red_fox", "common_name": "Red Fox", "scientific_name": "Vulpes vulpes", "taxon": "mammal", "description": "reddish-orange fox canid with white-tipped bushy tail"},
    {"species_id": "striped_hyena", "common_name": "Striped Hyena", "scientific_name": "Hyaena hyaena", "taxon": "mammal", "description": "sloping-backed striped nocturnal scavenger mammal with dorsal crest"},
    {"species_id": "spotted_hyena", "common_name": "Spotted Hyena", "scientific_name": "Crocuta crocuta", "taxon": "mammal", "description": "robust spotted African hyena predator mammal"},
    {"species_id": "indian_pangolin", "common_name": "Indian Pangolin", "scientific_name": "Manis crassicaudata", "taxon": "mammal", "description": "armored scaly mammal covered in large overlapping keratin scales"},
    {"species_id": "honey_badger", "common_name": "Honey Badger", "scientific_name": "Mellivora capensis", "taxon": "mammal", "description": "low-slung black mammal with broad silver-grey mantle across back"},
    {"species_id": "eurasian_otter", "common_name": "Otter", "scientific_name": "Lutra lutra", "taxon": "mammal", "description": "sleek aquatic brown otter mammal with webbed feet and long tapering tail"},
    {"species_id": "indian_grey_mongoose", "common_name": "Indian Grey Mongoose", "scientific_name": "Urva edwardsii", "taxon": "mammal", "description": "grizzled grey elongated mongoose mammal with pointed snout"},
    {"species_id": "kangaroo", "common_name": "Red Kangaroo", "scientific_name": "Osphranter rufus", "taxon": "mammal", "description": "large hopping Australian marsupial mammal with strong hind legs and tail"},
    {"species_id": "koala", "common_name": "Koala", "scientific_name": "Phascolarctos cinereus", "taxon": "mammal", "description": "grey eucalyptus-dwelling Australian marsupial with round fluffy ears"},
    {"species_id": "dromedary_camel", "common_name": "Camel", "scientific_name": "Camelus dromedarius", "taxon": "mammal", "description": "tall desert camelid mammal with single dorsal hump and long neck"},
    {"species_id": "moose", "common_name": "Moose", "scientific_name": "Alces alces", "taxon": "mammal", "description": "giant dark-brown deer ungulate with broad palmate antlers"},
    # Broad Pan-Indian & Global Birds
    {"species_id": "spotted_owlet", "common_name": "Spotted Owlet", "scientific_name": "Athene brama", "taxon": "bird", "description": "small stocky grey-brown owl bird spotted with white and bright yellow eyes"},
    {"species_id": "barn_owl", "common_name": "Barn Owl", "scientific_name": "Tyto alba", "taxon": "bird", "description": "pale nocturnal owl bird with heart-shaped white facial disc"},
    {"species_id": "white_throated_kingfisher", "common_name": "White-throated Kingfisher", "scientific_name": "Halcyon smyrnensis", "taxon": "bird", "description": "bright turquoise blue kingfisher bird with chestnut head, white breast, and red bill"},
    {"species_id": "bald_eagle", "common_name": "Bald Eagle", "scientific_name": "Haliaeetus leucocephalus", "taxon": "bird", "description": "large dark raptor bird of prey with stark white head and hooked yellow beak"},
    {"species_id": "golden_eagle", "common_name": "Golden Eagle", "scientific_name": "Aquila chrysaetos", "taxon": "bird", "description": "large dark brown mountain eagle raptor bird of prey"},
    {"species_id": "sarus_crane", "common_name": "Sarus Crane", "scientific_name": "Antigone antigone", "taxon": "bird", "description": "tallest flying grey wetland crane bird with bare red head and neck"},
    {"species_id": "greater_flamingo", "common_name": "Greater Flamingo", "scientific_name": "Phoenicopterus roseus", "taxon": "bird", "description": "tall pale-pink wading flamingo bird with long thin legs and curved beak"},
    {"species_id": "painted_stork", "common_name": "Painted Stork", "scientific_name": "Mycteria leucocephala", "taxon": "bird", "description": "large white wetland stork bird with yellow downcurved bill, orange face, and pink wing feathers"},
    {"species_id": "hoopoe", "common_name": "Eurasian Hoopoe", "scientific_name": "Upupa epops", "taxon": "bird", "description": "cinnamon bird with black-and-white striped wings and prominent fan-like crest"},
    {"species_id": "rose_ringed_parakeet", "common_name": "Rose-ringed Parakeet", "scientific_name": "Psittacula krameri", "taxon": "bird", "description": "bright green long-tailed parrot parakeet bird with hooked red beak"},
    {"species_id": "king_penguin", "common_name": "Penguin", "scientific_name": "Aptenodytes patagonicus", "taxon": "bird", "description": "flightless upright black-and-white penguin seabird with orange neck patch"},
    {"species_id": "ostrich", "common_name": "Ostrich", "scientific_name": "Struthio camelus", "taxon": "bird", "description": "giant flightless long-necked bird with plumed wings and powerful legs"},
    {"species_id": "large_billed_crow", "common_name": "Jungle Crow", "scientific_name": "Corvus macrorhynchos", "taxon": "bird", "description": "all-black corvid crow raven bird with heavy dark bill"},
    # Additional iconic global & pan-Indian taxa (open-world offline catalog)
    {"species_id": "binturong", "common_name": "Binturong (Bearcat)", "scientific_name": "Arctictis binturong", "taxon": "mammal", "description": "shaggy black arboreal Southeast Asian viverrid mammal with pale whiskered face and prehensile tail"},
    {"species_id": "okapi", "common_name": "Okapi", "scientific_name": "Okapia johnstoni", "taxon": "mammal", "description": "chestnut forest giraffid mammal with zebra-striped hindquarters and legs"},
    {"species_id": "malayan_tapir", "common_name": "Tapir", "scientific_name": "Tapirus indicus", "taxon": "mammal", "description": "stout black-and-white forest mammal with short prehensile trunk-like snout"},
    {"species_id": "capybara", "common_name": "Capybara", "scientific_name": "Hydrochoerus hydrochaeris", "taxon": "mammal", "description": "giant semi-aquatic brown barrel-shaped rodent mammal"},
    {"species_id": "giant_anteater", "common_name": "Giant Anteater", "scientific_name": "Myrmecophaga tridactyla", "taxon": "mammal", "description": "mammal with extremely long tubular snout and huge bushy tail"},
    {"species_id": "nine_banded_armadillo", "common_name": "Armadillo", "scientific_name": "Dasypus novemcinctus", "taxon": "mammal", "description": "small armored mammal covered in bony dermal plates and bands"},
    {"species_id": "platypus", "common_name": "Platypus", "scientific_name": "Ornithorhynchus anatinus", "taxon": "mammal", "description": "semi-aquatic Australian mammal with flat duck-like bill and beaver tail"},
    {"species_id": "meerkat", "common_name": "Meerkat", "scientific_name": "Suricata suricatta", "taxon": "mammal", "description": "slender upright-standing mongoose mammal with dark eye rings"},
    {"species_id": "nilgai", "common_name": "Nilgai (Blue Bull)", "scientific_name": "Boselaphus tragocamelus", "taxon": "mammal", "description": "large Indian antelope mammal with sloping back, white throat bib, and short horns"},
    {"species_id": "blackbuck", "common_name": "Blackbuck", "scientific_name": "Antilope cervicapra", "taxon": "mammal", "description": "graceful Indian antelope with long spiraled horns and contrasting dark back and white belly"},
    {"species_id": "hoolock_gibbon", "common_name": "Hoolock Gibbon", "scientific_name": "Hoolock hoolock", "taxon": "mammal", "description": "tailless arboreal ape primate with long arms and white brow band"},
    {"species_id": "cassowary", "common_name": "Southern Cassowary", "scientific_name": "Casuarius casuarius", "taxon": "bird", "description": "giant glossy-black flightless rainforest bird with tall horn-like casque and bright blue-red neck"},
    {"species_id": "shoebill", "common_name": "Shoebill Stork", "scientific_name": "Balaeniceps rex", "taxon": "bird", "description": "tall grey wetland bird with huge shoe-shaped hooked bill"},
    {"species_id": "toco_toucan", "common_name": "Toucan", "scientific_name": "Ramphastos toco", "taxon": "bird", "description": "black rainforest bird with enormous bright orange bill"},
    {"species_id": "green_iguana", "common_name": "Green Iguana", "scientific_name": "Iguana iguana", "taxon": "reptile", "description": "large green herbivorous lizard reptile with dorsal spines and dewlap"},
    {"species_id": "tokay_gecko", "common_name": "Tokay Gecko", "scientific_name": "Gekko gecko", "taxon": "reptile", "description": "blue-grey nocturnal gecko lizard covered in bright orange-red spots"},
    {"species_id": "goliath_birdeater", "common_name": "Tarantula Spider", "scientific_name": "Theraphosa blondi", "taxon": "arachnid", "description": "large hairy eight-legged spider arachnid"},
    {"species_id": "emperor_scorpion", "common_name": "Scorpion", "scientific_name": "Pandinus imperator", "taxon": "arachnid", "description": "glossy dark eight-legged arachnid with large pincers and curved stinging tail"},
    {"species_id": "octopus", "common_name": "Octopus", "scientific_name": "Octopus vulgaris", "taxon": "other", "description": "soft-bodied eight-armed marine cephalopod mollusk"},
]


def taxon_to_category(taxon: str | None) -> str:
    if not taxon:
        return CAT_OTHER_BIO
    return TAXON_TO_CATEGORY.get(str(taxon).strip().lower(), CAT_OTHER_BIO)


@dataclass
class TaxonEntry:
    species_id: str
    common_name: str
    scientific_name: str
    taxon: str
    category: str
    description: str
    in_reference_library: bool = False


class TaxonomyCatalog:
    """Extensible candidate catalog with cached BioCLIP text embeddings."""

    def __init__(self, entries: list[TaxonEntry], cache_path: Path | None = None):
        self.entries = entries
        self.by_id = {e.species_id: e for e in entries}
        self.cache_path = cache_path
        self._cat_emb: np.ndarray | None = None
        self._sp_emb: np.ndarray | None = None
        self._bg_proto: np.ndarray | None = None

    @classmethod
    def from_species_df(cls, sp_df: pd.DataFrame | None = None, cache_path: Path | None = None) -> "TaxonomyCatalog":
        entries_map: dict[str, TaxonEntry] = {}
        ref_ids: set[str] = set()
        if sp_df is not None and len(sp_df):
            for _, r in sp_df.iterrows():
                sid = str(r["species_id"]).strip()
                if not sid or sid == "bird":
                    continue
                taxon = str(r.get("taxon", "other")).strip().lower()
                in_ref = bool(r.get("in_reference_library", False)) and ("image" in str(r.get("modalities", "image")))
                if in_ref:
                    ref_ids.add(sid)
                entries_map[sid] = TaxonEntry(
                    species_id=sid,
                    common_name=str(r.get("common_name", sid)),
                    scientific_name=str(r.get("scientific_name", "")),
                    taxon=taxon,
                    category=taxon_to_category(taxon),
                    description=str(r.get("aliases", "")).replace(";", ", "),
                    in_reference_library=in_ref,
                )
        for item in DEFAULT_CATALOG_ENTRIES:
            sid = item["species_id"]
            if sid in entries_map:
                # enrich description while keeping reference metadata intact
                old = entries_map[sid]
                if item.get("description"):
                    old.description = f"{item['description']} ({old.description})".strip(" ()")
            else:
                entries_map[sid] = TaxonEntry(
                    species_id=sid,
                    common_name=item["common_name"],
                    scientific_name=item["scientific_name"],
                    taxon=item["taxon"],
                    category=taxon_to_category(item["taxon"]),
                    description=item["description"],
                    in_reference_library=sid in ref_ids,
                )
        return cls(list(entries_map.values()), cache_path=cache_path)

    def set_reference_species(self, ref_ids: set[str]) -> None:
        for e in self.entries:
            e.in_reference_library = e.species_id in ref_ids

    def _signature(self) -> str:
        payload = {
            "cats": CATEGORY_PROMPTS,
            "entries": [(e.species_id, e.common_name, e.scientific_name, e.category, e.description) for e in self.entries],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def ensure_text_embeddings(self, embedder) -> tuple[np.ndarray, np.ndarray]:
        """Compute or load cached BioCLIP text embeddings for categories and species."""
        if self._cat_emb is not None and self._sp_emb is not None:
            return self._cat_emb, self._sp_emb

        sig = self._signature()
        if self.cache_path and self.cache_path.exists():
            try:
                z: Any = np.load(self.cache_path, allow_pickle=False)
                if str(z["sig"]) == sig and z["cat_emb"].shape[0] == len(BIOLOGICAL_CATEGORIES) and z["sp_emb"].shape[0] == len(self.entries):
                    self._cat_emb = z["cat_emb"].astype(np.float32)
                    self._sp_emb = z["sp_emb"].astype(np.float32)
                    return self._cat_emb, self._sp_emb
            except Exception:
                pass

        cat_vecs = []
        for cat in BIOLOGICAL_CATEGORIES:
            E = embedder.encode_texts(CATEGORY_PROMPTS[cat])
            v = E.mean(axis=0)
            cat_vecs.append(v / (np.linalg.norm(v) + 1e-8))
        cat_emb = np.vstack(cat_vecs).astype(np.float32)

        prompts_a, prompts_b = [], []
        for e in self.entries:
            sci = f" ({e.scientific_name})" if e.scientific_name else ""
            desc = f", {e.description}" if e.description else ""
            prompts_a.append(f"a wildlife photograph of {e.common_name}{sci}{desc}")
            prompts_b.append(f"a camera trap or field photograph of {e.common_name}{sci}")
        Ea = embedder.encode_texts(prompts_a)
        Eb = embedder.encode_texts(prompts_b)
        sp_emb = 0.6 * Ea + 0.4 * Eb
        sp_emb = (sp_emb / np.maximum(np.linalg.norm(sp_emb, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

        self._cat_emb, self._sp_emb = cat_emb, sp_emb
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(self.cache_path, sig=np.array(sig), cat_emb=cat_emb, sp_emb=sp_emb)
            except Exception:
                pass
        return cat_emb, sp_emb

    def predict_category(self, img_emb: np.ndarray, embedder, temp: float = 30.0) -> dict[str, float]:
        """Calibrated biological category probability distribution."""
        cat_emb, _ = self.ensure_text_embeddings(embedder)
        v = img_emb / (np.linalg.norm(img_emb) + 1e-8)
        logits = (v @ cat_emb.T) * temp
        logits = logits - logits.max()
        ex = np.exp(logits)
        probs = ex / ex.sum()
        return {cat: float(p) for cat, p in zip(BIOLOGICAL_CATEGORIES, probs)}

    def ensure_background_prototype(self, embedder, bg_dir: Path | None = None) -> np.ndarray | None:
        """Compute/cache a generic empty-forest prototype from empty reference images (never field/test data)."""
        if self._bg_proto is not None:
            return self._bg_proto
        if self.cache_path and self.cache_path.exists():
            try:
                z_bg: Any = np.load(self.cache_path, allow_pickle=False)
                if "bg_proto" in z_bg and z_bg["bg_proto"].size > 0:
                    self._bg_proto = z_bg["bg_proto"].astype(np.float32)
                    return self._bg_proto
            except Exception:
                pass
        cand_dir = bg_dir
        if cand_dir is None:
            default_bg = Path(__file__).resolve().parent.parent / "data" / "real" / "reference" / "images" / "_background"
            if default_bg.exists():
                cand_dir = default_bg
        if cand_dir and cand_dir.exists():
            from . import image as I

            imgs = [I.enhance(I.load_image(p)) for p in sorted(cand_dir.glob("*.jpg"))[:24]]
            if imgs:
                embs = embedder.encode_batch(imgs)
                proto = embs.mean(axis=0)
                self._bg_proto = (proto / (np.linalg.norm(proto) + 1e-8)).astype(np.float32)
                if self.cache_path and self.cache_path.exists():
                    try:
                        prev_npz: Any = np.load(self.cache_path, allow_pickle=False)
                        old: dict[str, Any] = {str(k): prev_npz[k] for k in prev_npz.files}
                        if hasattr(prev_npz, "close"):
                            prev_npz.close()
                        old["bg_proto"] = self._bg_proto
                        np.savez(self.cache_path, **old)
                    except Exception:
                        pass
                return self._bg_proto
        return None

    def biological_signal_score(self, full_emb: np.ndarray, embedder) -> tuple[float, str]:
        """Estimate whether a full frame contains a biological organism vs empty/non-biological content."""
        _, sp_emb = self.ensure_text_embeddings(embedder)
        v = full_emb / (np.linalg.norm(full_emb) + 1e-8)
        max_sp_sim = float((v @ sp_emb.T).max())
        if max_sp_sim < 0.245:
            return 0.18, "low biological taxon match (likely non-biological object or empty scene)"
        bg_proto = self.ensure_background_prototype(embedder)
        if bg_proto is not None:
            bg_sim = float(v @ bg_proto)
            if bg_sim >= 0.62 and (bg_sim - max_sp_sim) >= 0.30:
                return 0.15, "matches empty camera-trap background library"
        return float(np.clip((max_sp_sim - 0.18) / 0.12, 0.65, 0.99)), ""

    def rank_species(
        self,
        img_emb: np.ndarray,
        embedder,
        cat_probs: dict[str, float] | None = None,
        top_k: int = 5,
        temp: float = 22.0,
    ) -> list[dict]:
        """Rank zero-shot species candidates with Brier-validated temperature scaling."""
        if cat_probs is None:
            cat_probs = self.predict_category(img_emb, embedder)
        _, sp_emb = self.ensure_text_embeddings(embedder)
        v = img_emb / (np.linalg.norm(img_emb) + 1e-8)
        raw_sims = (v @ sp_emb.T).astype(np.float64)

        bio_cat_probs = {k: float(cat_probs.get(k, 0.0)) for k in BIOLOGICAL_CATEGORIES if k != CAT_NON_BIO}
        top_cat = max(bio_cat_probs, key=lambda k: bio_cat_probs[k])
        sorted_cats = sorted(bio_cat_probs.items(), key=lambda kv: -kv[1])
        cat_margin = sorted_cats[0][1] - sorted_cats[1][1] if len(sorted_cats) > 1 else 1.0
        confident_cat = bio_cat_probs[top_cat] >= 0.45 and cat_margin >= 0.08
        allowed_cats = {k for k, p in bio_cat_probs.items() if p >= max(0.18, 0.45 * bio_cat_probs[top_cat])}
        if confident_cat:
            allowed_cats = {top_cat} | {k for k, p in bio_cat_probs.items() if p >= 0.25}

        # Hierarchical category prior + category consistency mask (non-saturated temp=22.0)
        cat_prior = np.array([max(bio_cat_probs.get(e.category, 0.02), 1e-3) for e in self.entries])
        cat_penalty = np.array([
            0.0 if e.category in allowed_cats else (-1000.0 if confident_cat else np.log(0.25))
            for e in self.entries
        ])
        scores = raw_sims * temp + 0.8 * np.log(cat_prior) + cat_penalty
        scores = scores - scores.max()
        probs = np.exp(scores)
        probs = probs / probs.sum()

        order = np.argsort(-probs)[:top_k]
        top_probs = [float(probs[int(i)]) for i in order]
        margin = (top_probs[0] - top_probs[1]) if len(top_probs) >= 2 else top_probs[0]
        out = []
        for _, idx in enumerate(order):
            ii = int(idx)
            e = self.entries[ii]
            rsim = float(raw_sims[ii])
            rel_p = float(probs[ii])
            sim_strength = float(np.clip((rsim - 0.16) / 0.22, 0.0, 1.0))
            cal_conf = float(np.clip((0.50 * rel_p + 0.50 * sim_strength) * (0.75 + 0.25 * min(1.0, margin * 2.5)), 0.10, 0.88))
            out.append({
                "species_id": e.species_id,
                "common_name": e.common_name,
                "scientific_name": e.scientific_name,
                "category": e.category,
                "taxon": e.taxon,
                "prob": round(rel_p, 4),
                "calibrated_confidence": round(cal_conf, 4),
                "raw_sim": round(rsim, 4),
                "in_reference_library": bool(e.in_reference_library),
                "source": "zero_shot_bioclip",
            })
        return out
