# Catálogo fijo: 100 categorías, 90 para adaptar y 10 reservadas

El catálogo importado se conserva: no se reemplazaron clases después de ver las métricas. Incluye personas, 14 categorías animales y objetos de vivienda, cocina, trabajo, vestimenta y transporte. La variedad responde al objetivo futuro de percepción semántica; no constituye todavía un benchmark de mapas.

La auditoría original da al menos **10 videos train y 3 videos val** por categoría seleccionada. Train oficial se usó para priorizar soporte y val oficial para viabilidad antes de evaluar hold-out. No se seleccionaron categorías por resultados del hold-out. Esto no garantiza soporte en cada mitad de val: earphone, pencil y stool no tienen muestras en el dev preparado para adaptación.

Las diez reservadas son dog, koala, cabinet, pillow, bowl, towel, microphone, camera, car y toy. Cubren animales, objetos domésticos, equipo y transporte. Se excluyen sus instancias etiquetadas de las muestras usadas para actualizar pesos de SAM/CLIP y de la selección de checkpoint de adaptación; permanecen en el catálogo de inferencia. Los modelos preentrenados pueden conocerlas. Sus nombres participan en el vocabulario y la KL de CLIP; no es aprendizaje zero-shot desde cero ni ausencia total de exposición visual en fondos.

El muestreo fija hasta 200 muestras train y 20 dev por categoría base, alternando videos e instancias sin reemplazo. El resultado efectivo es 13.394/1.323 muestras, no los límites globales de 18.000/1.800. No hay reemplazo para inflar clases con menos datos. Las diferencias de soporte requieren métricas por clase y varias semillas; no deben confundirse frames con observaciones independientes.

La tabla separa soporte **oficial anterior al filtrado** y muestras **efectivamente usadas para adaptar**. Cero muestras de una reservada no significa que LV-VIS no la contenga. Val oficial incluye disponibilidad estructural de dev y hold-out, no resultados de evaluación. El [CSV completo](../results/observed/category_support.csv) añade soporte y diversidad efectiva de las muestras preparadas.

| ID | Categoría | Reservada | Videos train oficial | Instancias train oficial | Videos val oficial | Instancias val oficial | Muestras train / dev |
|---:|---|:---:|---:|---:|---:|---:|---:|
| 773 | person |  | 2092 | 2732 | 495 | 569 | 200 / 20 |
| 107 | bird |  | 74 | 90 | 29 | 40 | 200 / 20 |
| 346 | dog | Sí | 51 | 64 | 7 | 7 | 0 / 0 |
| 213 | cat |  | 22 | 33 | 3 | 3 | 155 / 6 |
| 427 | fish |  | 26 | 61 | 8 | 10 | 200 / 20 |
| 961 | snake |  | 25 | 27 | 13 | 13 | 132 / 20 |
| 723 | octopus_(animal) |  | 25 | 27 | 10 | 10 | 123 / 20 |
| 544 | hippopotamus |  | 30 | 44 | 17 | 21 | 199 / 20 |
| 600 | koala | Sí | 28 | 43 | 12 | 14 | 0 / 0 |
| 489 | gorilla |  | 24 | 41 | 13 | 22 | 191 / 20 |
| 1149 | walrus |  | 20 | 32 | 7 | 14 | 130 / 13 |
| 357 | dragonfly |  | 22 | 22 | 12 | 16 | 93 / 20 |
| 90 | beetle |  | 17 | 21 | 8 | 12 | 90 / 19 |
| 415 | ferret |  | 10 | 14 | 3 | 3 | 67 / 5 |
| 1182 | wolf |  | 10 | 14 | 4 | 5 | 67 / 11 |
| 224 | chair |  | 82 | 144 | 13 | 18 | 200 / 20 |
| 1044 | table |  | 71 | 74 | 22 | 24 | 200 / 20 |
| 970 | sofa |  | 52 | 64 | 9 | 9 | 200 / 20 |
| 331 | desk |  | 49 | 56 | 8 | 11 | 200 / 13 |
| 173 | cabinet | Sí | 41 | 64 | 12 | 15 | 0 / 0 |
| 317 | curtain |  | 43 | 57 | 12 | 17 | 200 / 20 |
| 784 | pillow | Sí | 40 | 79 | 6 | 7 | 0 / 0 |
| 84 | bed |  | 19 | 19 | 4 | 4 | 89 / 4 |
| 359 | drawer |  | 26 | 73 | 6 | 15 | 200 / 20 |
| 352 | doorknob |  | 32 | 33 | 3 | 5 | 151 / 14 |
| 1146 | wall_socket |  | 47 | 54 | 9 | 10 | 200 / 20 |
| 438 | flowerpot |  | 41 | 60 | 6 | 11 | 200 / 10 |
| 497 | green_plants_(potted_plants) |  | 50 | 76 | 10 | 16 | 200 / 20 |
| 744 | painting |  | 44 | 74 | 3 | 3 | 200 / 9 |
| 948 | sink |  | 16 | 36 | 4 | 8 | 176 / 20 |
| 860 | refrigerator |  | 12 | 14 | 4 | 4 | 68 / 16 |
| 22 | armchair |  | 12 | 12 | 4 | 4 | 55 / 13 |
| 1009 | stool |  | 12 | 15 | 3 | 3 | 62 / 0 |
| 1128 | vase |  | 18 | 21 | 3 | 3 | 86 / 6 |
| 1172 | whiteboard |  | 12 | 12 | 3 | 3 | 55 / 16 |
| 135 | bottle |  | 94 | 163 | 27 | 38 | 200 / 20 |
| 145 | box |  | 80 | 112 | 15 | 18 | 200 / 20 |
| 598 | knife |  | 83 | 98 | 38 | 40 | 200 / 20 |
| 142 | bowl | Sí | 53 | 71 | 33 | 42 | 0 / 0 |
| 156 | bucket |  | 49 | 61 | 7 | 9 | 200 / 16 |
| 796 | plate |  | 40 | 59 | 22 | 26 | 200 / 20 |
| 314 | cup |  | 37 | 56 | 12 | 19 | 200 / 20 |
| 746 | pan_(for_cooking) |  | 35 | 57 | 11 | 16 | 200 / 20 |
| 248 | chopping_board |  | 24 | 24 | 27 | 27 | 118 / 20 |
| 475 | glass_(drink_container) |  | 21 | 34 | 12 | 20 | 142 / 20 |
| 379 | dustpan |  | 23 | 28 | 5 | 6 | 151 / 20 |
| 413 | faucet |  | 19 | 22 | 3 | 4 | 96 / 18 |
| 988 | spoon |  | 13 | 15 | 12 | 14 | 55 / 20 |
| 903 | scissors |  | 15 | 16 | 4 | 4 | 67 / 12 |
| 1095 | towel | Sí | 29 | 33 | 8 | 8 | 0 / 0 |
| 65 | basket |  | 16 | 18 | 5 | 5 | 100 / 8 |
| 795 | plastic_bag |  | 27 | 34 | 4 | 5 | 159 / 15 |
| 1103 | trash_can |  | 21 | 30 | 3 | 3 | 146 / 3 |
| 675 | microphone | Sí | 38 | 45 | 6 | 9 | 0 / 0 |
| 219 | cellular_telephone |  | 33 | 37 | 5 | 8 | 171 / 12 |
| 398 | electric_drill |  | 20 | 22 | 5 | 10 | 117 / 4 |
| 282 | computer_keyboard |  | 18 | 19 | 6 | 6 | 89 / 19 |
| 688 | monitor_(computer_equipment) |  | 17 | 19 | 7 | 8 | 71 / 20 |
| 181 | camera | Sí | 14 | 15 | 6 | 14 | 0 / 0 |
| 384 | earphone |  | 10 | 11 | 6 | 8 | 47 / 0 |
| 695 | mouse_(computer_equipment) |  | 10 | 10 | 3 | 3 | 34 / 5 |
| 924 | shaver_(electric) |  | 26 | 36 | 8 | 9 | 174 / 20 |
| 412 | fan |  | 10 | 11 | 3 | 3 | 51 / 10 |
| 467 | gas_stove |  | 10 | 11 | 3 | 3 | 43 / 6 |
| 522 | handsaw |  | 26 | 39 | 10 | 11 | 177 / 15 |
| 766 | pencil |  | 19 | 43 | 4 | 12 | 200 / 0 |
| 48 | ballpoint_pen |  | 14 | 19 | 6 | 6 | 81 / 18 |
| 1112 | trousers |  | 248 | 280 | 33 | 34 | 200 / 20 |
| 527 | hat |  | 187 | 213 | 8 | 9 | 200 / 20 |
| 932 | shoe |  | 180 | 355 | 25 | 56 | 200 / 20 |
| 1153 | watch |  | 155 | 157 | 36 | 36 | 200 / 20 |
| 981 | spectacles |  | 95 | 98 | 11 | 11 | 200 / 20 |
| 479 | glove |  | 83 | 134 | 21 | 35 | 200 / 20 |
| 361 | dress |  | 41 | 41 | 6 | 6 | 198 / 9 |
| 1033 | sweater |  | 35 | 36 | 7 | 7 | 164 / 19 |
| 572 | jacket |  | 28 | 32 | 6 | 6 | 138 / 9 |
| 38 | backpack |  | 18 | 23 | 3 | 4 | 90 / 5 |
| 968 | sock |  | 23 | 39 | 5 | 9 | 157 / 12 |
| 266 | coat |  | 15 | 20 | 3 | 3 | 91 / 6 |
| 196 | car_(automobile) | Sí | 92 | 203 | 11 | 19 | 0 / 0 |
| 1114 | truck |  | 32 | 40 | 3 | 4 | 179 / 4 |
| 1167 | wheel |  | 74 | 212 | 11 | 56 | 200 / 20 |
| 857 | rearview_mirror |  | 30 | 44 | 6 | 10 | 163 / 17 |
| 613 | lawn_mower |  | 29 | 40 | 6 | 6 | 190 / 10 |
| 123 | boat |  | 22 | 39 | 4 | 5 | 154 / 11 |
| 532 | headlight |  | 20 | 38 | 4 | 9 | 146 / 15 |
| 621 | license_plate |  | 20 | 23 | 3 | 3 | 92 / 10 |
| 1015 | streetlight |  | 18 | 29 | 3 | 6 | 110 / 9 |
| 366 | drone |  | 17 | 22 | 8 | 9 | 106 / 20 |
| 130 | book |  | 35 | 57 | 8 | 10 | 200 / 16 |
| 1097 | toy | Sí | 30 | 49 | 7 | 11 | 0 / 0 |
| 237 | chessboard |  | 32 | 60 | 5 | 5 | 200 / 15 |
| 56 | barbell |  | 32 | 35 | 4 | 4 | 161 / 10 |
| 45 | ball |  | 17 | 33 | 4 | 9 | 146 / 1 |
| 368 | drum_(musical_instrument) |  | 25 | 58 | 6 | 8 | 200 / 15 |
| 747 | papaya |  | 30 | 77 | 11 | 24 | 200 / 20 |
| 490 | gourd |  | 21 | 47 | 7 | 7 | 200 / 14 |
| 416 | fig_(fruit) |  | 18 | 75 | 7 | 21 | 200 / 20 |
| 888 | salmon_(food) |  | 19 | 24 | 10 | 33 | 100 / 20 |
| 604 | lamb-chop |  | 19 | 28 | 9 | 14 | 131 / 20 |
