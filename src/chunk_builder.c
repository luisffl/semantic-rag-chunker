#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cjson/cJSON.h"

// Parámetros configurables
#define VECTOR_DIM 1024
#define MAX_FRASE_LEN 1000
#define UMBRAL_SIMILARIDAD_BASE 0.85
#define UMBRAL_SIMILARIDAD_MIN 0.70
#define TOKENS_POR_CHUNK 400
#define TOKENS_OVERLAP 0
#define MAX_INTENTOS_CONSECUTIVOS 5  // Límite de intentos antes de forzar progreso
#define MIN_FRASES_POR_CHUNK 3       // Mínimo de frases antes de crear nuevo chunk

// Estructura para almacenar una frase con su información
typedef struct {
    char texto[MAX_FRASE_LEN];
    int tokens;
    double vector[VECTOR_DIM];
} Frase;

// Estructura para un chunk
typedef struct {
    Frase* frases;
    int num_frases;
    int capacidad;
    double vector_promedio[VECTOR_DIM];
    int total_tokens;
} Chunk;

// Función para calcular el producto punto de dos vectores
double producto_punto(double* v1, double* v2) {
    double suma = 0.0;
    for (int i = 0; i < VECTOR_DIM; i++) {
        suma += v1[i] * v2[i];
    }
    return suma;
}

// Función para calcular la norma (magnitud) de un vector
double norma_vector(double* v) {
    double suma = 0.0;
    for (int i = 0; i < VECTOR_DIM; i++) {
        suma += v[i] * v[i];
    }
    return sqrt(suma);
}

// Función para calcular la similaridad coseno entre dos vectores
double similaridad_coseno(double* v1, double* v2) {
    double dot = producto_punto(v1, v2);
    double norma1 = norma_vector(v1);
    double norma2 = norma_vector(v2);
    
    if (norma1 == 0.0 || norma2 == 0.0) {
        return 0.0;
    }
    
    return dot / (norma1 * norma2);
}

// Función para calcular umbral dinámico basado en longitud de tokens
double calcular_umbral_dinamico(int tokens_frase, double tokens_promedio) {
    double ratio = (double)tokens_frase / tokens_promedio;
    
    if (ratio < 0.5) {
        return UMBRAL_SIMILARIDAD_MIN;
    } else if (ratio < 1.0) {
        return UMBRAL_SIMILARIDAD_MIN + 
               (UMBRAL_SIMILARIDAD_BASE - UMBRAL_SIMILARIDAD_MIN) * (ratio / 1.0);
    }
    
    return UMBRAL_SIMILARIDAD_BASE;
}

// Función para calcular similaridad ponderada por longitud
double calcular_similaridad_ponderada(Chunk* chunk, Frase* nueva_frase, double similaridad_coseno_raw) {
    if (chunk->num_frases == 0) return 1.0;
    
    double tokens_promedio_chunk = (double)chunk->total_tokens / chunk->num_frases;
    double ratio_longitud = (double)nueva_frase->tokens / tokens_promedio_chunk;
    
    double factor_boost = 1.0;
    if (ratio_longitud < 0.3) {
        factor_boost = 1.15;
    } else if (ratio_longitud < 0.6) {
        factor_boost = 1.08;
    }
    
    double similaridad_ponderada = similaridad_coseno_raw * factor_boost;
    if (similaridad_ponderada > 1.0) similaridad_ponderada = 1.0;
    
    return similaridad_ponderada;
}

// Función para calcular el vector promedio ponderado de un chunk
void calcular_vector_promedio(Chunk* chunk) {
    for (int i = 0; i < VECTOR_DIM; i++) {
        chunk->vector_promedio[i] = 0.0;
    }
    
    if (chunk->total_tokens == 0) return;
    
    for (int f = 0; f < chunk->num_frases; f++) {
        double peso = (double)chunk->frases[f].tokens / chunk->total_tokens;
        
        for (int i = 0; i < VECTOR_DIM; i++) {
            chunk->vector_promedio[i] += chunk->frases[f].vector[i] * peso;
        }
    }
}

// Función para crear un nuevo chunk
Chunk* crear_chunk() {
    Chunk* chunk = (Chunk*)malloc(sizeof(Chunk));
    chunk->capacidad = 20;
    chunk->frases = (Frase*)malloc(chunk->capacidad * sizeof(Frase));
    chunk->num_frases = 0;
    chunk->total_tokens = 0;
    
    for (int i = 0; i < VECTOR_DIM; i++) {
        chunk->vector_promedio[i] = 0.0;
    }
    
    return chunk;
}

// Función para añadir una frase a un chunk
void añadir_frase_a_chunk(Chunk* chunk, Frase* frase) {
    if (chunk->num_frases >= chunk->capacidad) {
        chunk->capacidad *= 2;
        chunk->frases = (Frase*)realloc(chunk->frases, chunk->capacidad * sizeof(Frase));
    }
    
    chunk->frases[chunk->num_frases] = *frase;
    chunk->num_frases++;
    chunk->total_tokens += frase->tokens;
    
    calcular_vector_promedio(chunk);
}

// Función para simular qué pasaría si añadiéramos una frase
double simular_añadir_frase(Chunk* chunk, Frase* nueva_frase) {
    if (chunk->num_frases == 0) {
        return 1.0;
    }
    
    double nuevo_promedio[VECTOR_DIM];
    int nuevo_total_tokens = chunk->total_tokens + nueva_frase->tokens;
    
    if (nuevo_total_tokens == 0) return 0.0;
    
    for (int i = 0; i < VECTOR_DIM; i++) {
        nuevo_promedio[i] = 0.0;
    }
    
    // Añadir contribución de las frases existentes
    for (int f = 0; f < chunk->num_frases; f++) {
        double peso = (double)chunk->frases[f].tokens / nuevo_total_tokens;
        for (int i = 0; i < VECTOR_DIM; i++) {
            nuevo_promedio[i] += chunk->frases[f].vector[i] * peso;
        }
    }
    
    // Añadir contribución de la nueva frase
    double peso_nueva = (double)nueva_frase->tokens / nuevo_total_tokens;
    for (int i = 0; i < VECTOR_DIM; i++) {
        nuevo_promedio[i] += nueva_frase->vector[i] * peso_nueva;
    }
    
    return similaridad_coseno(chunk->vector_promedio, nuevo_promedio);
}

// Función para encontrar el índice de inicio del overlap
int encontrar_inicio_overlap(Chunk* chunk, int tokens_objetivo) {
    if (chunk->num_frases == 0) return 0;
    
    int tokens_acumulados = 0;
    int indice = chunk->num_frases - 1;
    
    while (indice >= 0 && tokens_acumulados < tokens_objetivo) {
        int tokens_con_esta_frase = tokens_acumulados + chunk->frases[indice].tokens;
        
        if (tokens_con_esta_frase > tokens_objetivo * 1.5 && tokens_acumulados > 0) {
            break;
        }
        
        tokens_acumulados = tokens_con_esta_frase;
        indice--;
    }
    
    indice++;
    
    if (indice < 0) indice = 0;
    if (indice >= chunk->num_frases) indice = chunk->num_frases - 1;
    
    return indice;
}

// Función para inicializar un chunk con overlap del anterior
void inicializar_chunk_con_overlap(Chunk* nuevo_chunk, Chunk* chunk_anterior) {
    int indice_inicio = encontrar_inicio_overlap(chunk_anterior, TOKENS_OVERLAP);
    
    for (int i = indice_inicio; i < chunk_anterior->num_frases; i++) {
        añadir_frase_a_chunk(nuevo_chunk, &chunk_anterior->frases[i]);
    }
}

// Función para parsear una línea del JSONL
int parsear_linea_jsonl(const char* linea, Frase* frase) {
    cJSON* json = cJSON_Parse(linea);
    if (json == NULL) {
        printf("ERROR: No se pudo parsear JSON\n");
        return 0;
    }
    
    memset(frase->texto, 0, MAX_FRASE_LEN);
    frase->tokens = 0;
    for (int i = 0; i < VECTOR_DIM; i++) {
        frase->vector[i] = 0.0;
    }
    
    // Obtener el texto
    cJSON* texto_json = cJSON_GetObjectItem(json, "frase");
    if (!texto_json) texto_json = cJSON_GetObjectItem(json, "text");
    if (!texto_json) texto_json = cJSON_GetObjectItem(json, "sentence");
    
    if (cJSON_IsString(texto_json)) {
        strncpy(frase->texto, texto_json->valuestring, MAX_FRASE_LEN - 1);
        frase->texto[MAX_FRASE_LEN - 1] = '\0';
    }
    
    // Obtener el número de tokens
    cJSON* tokens_json = cJSON_GetObjectItem(json, "tokens");
    if (!tokens_json) tokens_json = cJSON_GetObjectItem(json, "token_count");
    
    if (cJSON_IsNumber(tokens_json)) {
        frase->tokens = tokens_json->valueint;
    } else {
        // Si no hay tokens, estimar basado en longitud del texto
        frase->tokens = strlen(frase->texto) / 4; // Aproximación
        if (frase->tokens < 1) frase->tokens = 1;
    }
    
    // Obtener el vector
    cJSON* vector_json = cJSON_GetObjectItem(json, "embedding");
    
    if (cJSON_IsArray(vector_json)) {
        int i = 0;
        cJSON* elemento = NULL;
        cJSON_ArrayForEach(elemento, vector_json) {
            if (i < VECTOR_DIM && cJSON_IsNumber(elemento)) {
                frase->vector[i] = elemento->valuedouble;
                i++;
            }
        }
    }
    
    cJSON_Delete(json);
    return 1;
}

// Función principal de procesamiento
void procesar_archivo(const char* nombre_archivo) {
    FILE* archivo = fopen(nombre_archivo, "r");
    if (archivo == NULL) {
        printf("Error: No se pudo abrir el archivo %s\n", nombre_archivo);
        return;
    }
    
    char linea[50000];
    
    // Cargar todas las frases en memoria
    Frase* todas_las_frases = NULL;
    int num_frases_total = 0;
    int capacidad_frases = 100;
    todas_las_frases = (Frase*)malloc(capacidad_frases * sizeof(Frase));
    
    while (fgets(linea, sizeof(linea), archivo)) {
        if (num_frases_total >= capacidad_frases) {
            capacidad_frases *= 2;
            todas_las_frases = (Frase*)realloc(todas_las_frases, capacidad_frases * sizeof(Frase));
        }
        
        if (parsear_linea_jsonl(linea, &todas_las_frases[num_frases_total])) {
            num_frases_total++;
        }
    }
    fclose(archivo);
    
    printf("Total de frases cargadas: %d\n", num_frases_total);
    
    if (num_frases_total == 0) {
        printf("No se encontraron frases válidas en el archivo\n");
        free(todas_las_frases);
        return;
    }
    
    // Calcular estadísticas de tokens
    double total_tokens_todas = 0;
    int min_tokens = todas_las_frases[0].tokens;
    int max_tokens = todas_las_frases[0].tokens;
    
    for (int i = 0; i < num_frases_total; i++) {
        total_tokens_todas += todas_las_frases[i].tokens;
        if (todas_las_frases[i].tokens < min_tokens) min_tokens = todas_las_frases[i].tokens;
        if (todas_las_frases[i].tokens > max_tokens) max_tokens = todas_las_frases[i].tokens;
    }
    
    double tokens_promedio = total_tokens_todas / num_frases_total;
    
    printf("Estadísticas de tokens por frase:\n");
    printf("  Mínimo: %d tokens\n", min_tokens);
    printf("  Máximo: %d tokens\n", max_tokens);
    printf("  Promedio: %.1f tokens\n\n", tokens_promedio);
    
    // Procesar las frases en chunks
    Chunk** chunks = NULL;
    int num_chunks = 0;
    int capacidad_chunks = 10;
    chunks = (Chunk**)malloc(capacidad_chunks * sizeof(Chunk*));
    
    Chunk* chunk_actual = crear_chunk();
    int indice_frase = 0;
    int frases_rechazadas_consecutivas = 0;
    
    while (indice_frase < num_frases_total) {
        Frase* frase = &todas_las_frases[indice_frase];
        
        // Si el chunk está vacío, añadir la primera frase
        if (chunk_actual->num_frases == 0) {
            añadir_frase_a_chunk(chunk_actual, frase);
            printf("Chunk %d: Iniciado con frase %d (tokens: %d)\n", 
                   num_chunks + 1, indice_frase + 1, frase->tokens);
            indice_frase++;
            frases_rechazadas_consecutivas = 0;
            continue;
        }
        
        // Verificar límite de tokens
        int tokens_potenciales = chunk_actual->total_tokens + frase->tokens;
        
        // Condiciones para crear un nuevo chunk
        int debe_crear_nuevo_chunk = 0;
        
        // 1. Límite de tokens excedido
        if (tokens_potenciales > TOKENS_POR_CHUNK) {
            printf("  Límite de tokens alcanzado (%d + %d > %d)\n", 
                   chunk_actual->total_tokens, frase->tokens, TOKENS_POR_CHUNK);
            debe_crear_nuevo_chunk = 1;
        }
        // 2. Demasiadas frases rechazadas consecutivamente
        else if (frases_rechazadas_consecutivas >= MAX_INTENTOS_CONSECUTIVOS && 
                 chunk_actual->num_frases >= MIN_FRASES_POR_CHUNK) {
            printf("  Demasiadas frases rechazadas (%d), creando nuevo chunk\n", 
                   frases_rechazadas_consecutivas);
            debe_crear_nuevo_chunk = 1;
        }
        // 3. Evaluar similaridad
        else {
            double similaridad_coseno_raw = simular_añadir_frase(chunk_actual, frase);
            double similaridad_ponderada = calcular_similaridad_ponderada(chunk_actual, frase, similaridad_coseno_raw);
            double umbral_dinamico = calcular_umbral_dinamico(frase->tokens, tokens_promedio);
            
            // Si la similaridad es muy baja Y tenemos suficientes frases
            if (similaridad_ponderada < umbral_dinamico && 
                chunk_actual->num_frases >= MIN_FRASES_POR_CHUNK) {
                printf("  Similaridad insuficiente (%.3f < %.2f), creando nuevo chunk\n", 
                       similaridad_ponderada, umbral_dinamico);
                debe_crear_nuevo_chunk = 1;
                frases_rechazadas_consecutivas++;
            }
            // Si la similaridad es aceptable o el chunk es muy pequeño
            else {
                añadir_frase_a_chunk(chunk_actual, frase);
                indice_frase++;
                frases_rechazadas_consecutivas = 0;
                continue;
            }
        }
        
        // Crear nuevo chunk si es necesario
        if (debe_crear_nuevo_chunk) {
            // Pero primero, si el chunk actual es muy pequeño, forzar añadir la frase
            if (chunk_actual->num_frases < MIN_FRASES_POR_CHUNK && 
                tokens_potenciales <= TOKENS_POR_CHUNK * 1.2) {
                printf("  Chunk muy pequeño (%d frases), forzando inclusión\n", 
                       chunk_actual->num_frases);
                añadir_frase_a_chunk(chunk_actual, frase);
                indice_frase++;
                frases_rechazadas_consecutivas = 0;
                continue;
            }
            
            // Guardar el chunk actual
            if (num_chunks >= capacidad_chunks) {
                capacidad_chunks *= 2;
                chunks = (Chunk**)realloc(chunks, capacidad_chunks * sizeof(Chunk*));
            }
            chunks[num_chunks] = chunk_actual;
            num_chunks++;
            
            // Crear nuevo chunk con overlap
            chunk_actual = crear_chunk();
            if (num_chunks > 0) {
                inicializar_chunk_con_overlap(chunk_actual, chunks[num_chunks - 1]);
            }
            
            // Si aún nos quedan frases, añadir la actual al nuevo chunk
            if (indice_frase < num_frases_total) {
                añadir_frase_a_chunk(chunk_actual, frase);
                indice_frase++;
            }
            
            frases_rechazadas_consecutivas = 0;
        }
    }
    
    // Añadir el último chunk si tiene contenido
    if (chunk_actual->num_frases > 0) {
        if (num_chunks >= capacidad_chunks) {
            chunks = (Chunk**)realloc(chunks, (capacidad_chunks + 1) * sizeof(Chunk*));
        }
        chunks[num_chunks] = chunk_actual;
        num_chunks++;
    } else {
        free(chunk_actual->frases);
        free(chunk_actual);
    }
    
    // Mostrar resumen
    printf("\n========== RESUMEN ==========\n");
    printf("Total de frases procesadas: %d\n", num_frases_total);
    printf("Total de chunks creados: %d\n", num_chunks);
    printf("Configuración:\n");
    printf("  - Tokens objetivo por chunk: %d\n", TOKENS_POR_CHUNK);
    printf("  - Tokens de overlap: %d\n", TOKENS_OVERLAP);
    printf("  - Umbral similaridad base: %.2f\n", UMBRAL_SIMILARIDAD_BASE);
    printf("  - Umbral similaridad mínimo: %.2f\n", UMBRAL_SIMILARIDAD_MIN);
    printf("  - Mínimo frases por chunk: %d\n", MIN_FRASES_POR_CHUNK);
    printf("  - Máximo intentos consecutivos: %d\n\n", MAX_INTENTOS_CONSECUTIVOS);
    
    // Generar archivo JSON de salida
    printf("\n========== GENERANDO ARCHIVO DE SALIDA ==========\n");
    
    cJSON* json_salida = cJSON_CreateObject();
    cJSON_AddNumberToObject(json_salida, "total_chunks", num_chunks);
    cJSON_AddNumberToObject(json_salida, "total_frases_originales", num_frases_total);
    
    cJSON* array_chunks = cJSON_CreateArray();
    
    for (int i = 0; i < num_chunks; i++) {
        cJSON* chunk_json = cJSON_CreateObject();
        
        cJSON_AddNumberToObject(chunk_json, "chunk_id", i);
        
        // Calcular el tamaño real necesario para concatenar todas las frases
        int tamaño_necesario = 1; // Para el '\0' final
        for (int j = 0; j < chunks[i]->num_frases; j++) {
            tamaño_necesario += strlen(chunks[i]->frases[j].texto);
            if (j < chunks[i]->num_frases - 1) {
                tamaño_necesario += 1; // Para el espacio entre frases
            }
        }
        
        // Reservar memoria suficiente + buffer extra de seguridad
        char* texto_completo = (char*)malloc(tamaño_necesario + 100);
        if (texto_completo == NULL) {
            printf("Error: No se pudo asignar memoria para el chunk %d\n", i);
            continue;
        }
        texto_completo[0] = '\0';
        
        // Concatenar todas las frases del chunk de forma segura
        for (int j = 0; j < chunks[i]->num_frases; j++) {
            strcat(texto_completo, chunks[i]->frases[j].texto);
            if (j < chunks[i]->num_frases - 1) {
                int len = strlen(texto_completo);
                if (len > 0 && texto_completo[len-1] != '.' && 
                    texto_completo[len-1] != '!' && 
                    texto_completo[len-1] != '?') {
                    strcat(texto_completo, " ");
                }
            }
        }
        
        printf("Chunk %d: %d caracteres concatenados (buffer: %d)\n", 
               i, (int)strlen(texto_completo), tamaño_necesario + 100);
        
        cJSON_AddStringToObject(chunk_json, "texto", texto_completo);
       
        
        if (i < num_chunks - 1) {
            int tokens_overlap = 0;
            int frases_overlap = 0;
            
            for (int j = chunks[i]->num_frases - 1; j >= 0; j--) {
                tokens_overlap += chunks[i]->frases[j].tokens;
                frases_overlap++;
                if (tokens_overlap >= TOKENS_OVERLAP) break;
            }
            
            cJSON_AddNumberToObject(chunk_json, "total_chunks", num_chunks);
        }
        
        cJSON_AddItemToArray(array_chunks, chunk_json);
        free(texto_completo);
    }
    
    cJSON_AddItemToObject(json_salida, "chunks", array_chunks);
    
    // Escribir el archivo
    char nombre_salida[256];
    char base_nombre[256];
    strcpy(base_nombre, nombre_archivo);
    char* punto = strrchr(base_nombre, '.');
    if (punto) *punto = '\0';
    
    char *old_folder = strstr(base_nombre, "salidas_embeddings");
    char nueva_ruta[512];
    if (old_folder) {
        int offset = old_folder - base_nombre;
        strncpy(nueva_ruta, base_nombre, offset);
        nueva_ruta[offset] = '\0';
        strcat(nueva_ruta, "salidas_chunks");
        strcat(nueva_ruta, old_folder + strlen("salidas_embeddings"));
    } else {
        strcpy(nueva_ruta, base_nombre);
    }
    
    snprintf(nombre_salida, sizeof(nombre_salida), "%s_chunks.json", nueva_ruta);
    
    FILE* archivo_salida = fopen(nombre_salida, "w");
    if (archivo_salida) {
        char* json_string = cJSON_Print(json_salida);
        fprintf(archivo_salida, "%s", json_string);
        fclose(archivo_salida);
        
        printf("Archivo generado: %s\n", nombre_salida);
        
        free(json_string);
    } else {
        printf("Error: No se pudo crear el archivo de salida\n");
    }
    
    cJSON_Delete(json_salida);
    
    // Liberar memoria
    for (int i = 0; i < num_chunks; i++) {
        free(chunks[i]->frases);
        free(chunks[i]);
    }
    free(chunks);
    free(todas_las_frases);
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        printf("Uso: %s <archivo.jsonl>\n", argv[0]);
        return 1;
    }
    
    printf("=== CHUNKER SEMÁNTICO CON UMBRAL DINÁMICO ===\n");
    printf("Configuración:\n");
    printf("  - Umbral similaridad base: %.2f\n", UMBRAL_SIMILARIDAD_BASE);
    printf("  - Umbral similaridad mínimo: %.2f\n", UMBRAL_SIMILARIDAD_MIN);
    printf("  - Tokens objetivo por chunk: %d\n", TOKENS_POR_CHUNK);
    printf("  - Tokens de overlap: ~%d\n", TOKENS_OVERLAP);
    printf("  - Mínimo frases por chunk: %d\n", MIN_FRASES_POR_CHUNK);
    printf("  - Máximo intentos consecutivos: %d\n", MAX_INTENTOS_CONSECUTIVOS);
    printf("\nProcesando archivo: %s\n\n", argv[1]);
    
    procesar_archivo(argv[1]);
    
    return 0;
}