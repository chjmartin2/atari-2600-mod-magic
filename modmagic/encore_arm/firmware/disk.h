#ifndef MOD_MAGIC_HSD_H
#define MOD_MAGIC_HSD_H
/* Freestanding read-only Harmony SD access. The file must be in the FAT root.
   The one 512-byte cache belongs to the caller. All methods return 0 on success. */
#include <stdint.h>
typedef struct {
    uint8_t buf[512];
    uint32_t cached_lba, vol, fat, fat_sectors, data, clusters;
    uint32_t root_sector, root_sectors, root_cluster, root_entries;
    uint32_t file_cluster, cluster, cluster_index, size, pos;
    uint32_t ext_start[8],ext_cluster[8],anchors[16],prefix;
    uint8_t ext_count,anchors_n,stride_log2;
    uint8_t cached, high_capacity, fat_type, spc;
} Hsd;
enum { HSD_OK=0, HSD_CARD=1, HSD_IO=2, HSD_FS=3, HSD_NOT_FOUND=4,
       HSD_CHAIN=5, HSD_EOF=6 };
int hsd_mount(Hsd *s);
int hsd_fopen(Hsd *s,const char name[11]);
int hsd_open(Hsd *s,const char name[11]);
int hsd_read(Hsd *s,uint8_t *dst,unsigned count);
/* Random aligned file sector. Short final sectors are zero padded. */
int hsd_block(Hsd *s,uint32_t block,uint8_t *dst);
void hsd_rewind(Hsd *s);
static inline uint32_t hsd_size(const Hsd *s) { return s->size; }
#endif
