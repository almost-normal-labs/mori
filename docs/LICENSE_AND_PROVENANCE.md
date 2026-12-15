# Licencias, Atribución y Trazabilidad — Mori Global v11

**Organización:** Almost Normal Labs  
**Producto:** `mori.` *(nombre interno de paquete: `avescopio`)*  
**Fecha:** 2026-12-12

## 1. Separación limpia de licencias (código, pesos fundacionales y datos)

Para garantizar una publicación científica abierta **100% transparente y legalmente sólida**, este proyecto distingue explícitamente tres capas:

1. **Código fuente, scripts, parámetros de fusión/presencia v11 (`v11_fusion_params.json`, `6.34 KB`: `8` escalares Noisy-OR + `153` parámetros de cabeza de presencia) y motor JS/Python:**
   - Licencia: **Apache-2.0**.
   - No incluye código propietario ni modelos con licencia no comercial (`CC BY-NC-SA`, como BirdNET 2.4, fueron eliminados por completo de la pila v9/v10/v11).
2. **Modelos fundacionales redistribuibles (32 kHz nativo):**
   - **Google DeepMind Perch 2.0**: licencia **Apache-2.0**.
   - **Cornell BirdNET+ V3.0 Global 12K** (Zenodo `24362980`, nov. 2026): licencia **Apache-2.0**.
   - **Cornell BirdNET+ Geomodel V3.0.5 Global 14K**: licencia **Apache-2.0**.
3. **Conjuntos de datos usados para calibración/evaluación (NO redistribuidos):**
   - **WABAD v4** (Zenodo `20513304`, *World Annotated Bird Acoustic Dataset*): el campo estructurado de Zenodo declara `CC BY 4.0`, mientras que la descripción textual menciona restricción no comercial (`CC BY-NC`). Este proyecto **no redistribuye audios de WABAD** y documenta esta discrepancia para quienes deseen reutilizar comercialmente los parámetros derivados (`8` escalares Noisy-OR + cabeza de presencia de `153` parámetros).
   - **Powdermill AudioMoth** y **Cornell Soundscape Collections (`dec10`, `HSN`)**: usados exclusivamente como referencia de evaluación/calibración bajo sus licencias originales `CC BY 4.0`, sin redistribuir audio.

## 2. Reconciliación taxonómica versionada

Toda correspondencia de sinónimos (p. ej. `Psilorhinus morio → Cyanocorax morio`, `Habia fuscicauda → Driophlox fuscicauda`, `Empidonax occidentalis → Empidonax difficilis`, y el fallback geográfico explícito `Tyto furcata → Tyto alba`) queda registrada de forma reproducible y trazable en:
- `avescopio/models/sota-v11/avescopio_global_catalog.json` (`11,377` taxones globales, SHA-256 `aa376b29dbac...`)
- `avescopio/models/sota-v11/taxonomic_reconciliation.json`
