// Metal I/O only. MLX owns each destination for the whole synchronous call.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bridge.h"

enum { MaxLoads = 64, MaxBuffers = 8 };

API_AVAILABLE(macos(13.0))
@interface ApxMlxFiles : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLIOCommandQueue> queue;
@property(nonatomic, strong) NSMutableArray<id<MTLIOFileHandle>> *files;
@end

@implementation ApxMlxFiles
@end

int apx_mlx_files_open(const char *const *paths, size_t count, void **out) {
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            @try {
                ApxMlxFiles *set = [ApxMlxFiles new];
                set.device = MTLCreateSystemDefaultDevice();
                if (!set.device) return apx_mlx_io_fail("Metal device unavailable");
                MTLIOCommandQueueDescriptor *desc = [MTLIOCommandQueueDescriptor new];
                desc.type = MTLIOCommandQueueTypeConcurrent;
                desc.maxCommandBufferCount = MaxBuffers;
                NSError *error = nil;
                set.queue = [set.device newIOCommandQueueWithDescriptor:desc error:&error];
                if (!set.queue) return apx_mlx_io_fail(error.localizedDescription.UTF8String);
                set.files = [NSMutableArray arrayWithCapacity:count];
                for (size_t i = 0; i < count; ++i) {
                    NSURL *url = [NSURL fileURLWithFileSystemRepresentation:paths[i]
                                                              isDirectory:NO relativeToURL:nil];
                    id<MTLIOFileHandle> file = [set.device newIOFileHandleWithURL:url error:&error];
                    if (!file) return apx_mlx_io_fail(error.localizedDescription.UTF8String);
                    [set.files addObject:file];
                }
                *out = (__bridge_retained void *)set;
                return 0;
            } @catch (NSException *e) {
                return apx_mlx_io_fail(e.reason.UTF8String);
            }
        }
        return apx_mlx_io_fail("Metal I/O requires macOS 13 or newer");
    }
}

void apx_mlx_files_free(void *files) {
    @autoreleasepool {
        (void)CFBridgingRelease(files);
    }
}

int apx_mlx_files_read(void *files, const ApxMlxBatch *batches, size_t count) {
    if (!count || count > MaxBuffers)
        return apx_mlx_io_fail("invalid Metal I/O request count");
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            ApxMlxFiles *set = (__bridge ApxMlxFiles *)files;
            id<MTLIOCommandBuffer> commands[MaxBuffers] = {nil};
            size_t submitted = 0;
            @try {
                // Encode the entire group before the first commit. A malformed
                // destination must never leave behind a partially submitted group.
                for (size_t i = 0; i < count; ++i) {
                    const ApxMlxBatch *batch = &batches[i];
                    if (!batch->count || batch->count > MaxLoads)
                        return apx_mlx_io_fail("invalid Metal I/O batch size");
                    commands[i] = [set.queue commandBuffer];
                    if (!commands[i]) return apx_mlx_io_fail("no Metal I/O command buffer");
                    for (size_t j = 0; j < batch->count; ++j) {
                        const ApxMlxRead *r = &batch->reads[j];
                        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)r->buffer;
                        if (r->file >= set.files.count || ![dst conformsToProtocol:@protocol(MTLBuffer)] ||
                            dst.device != set.device || r->dest_offset > dst.length ||
                            !r->bytes || r->bytes > dst.length - r->dest_offset)
                            return apx_mlx_io_fail("invalid Metal I/O destination or file");
                        [commands[i] loadBuffer:dst offset:r->dest_offset size:r->bytes
                                   sourceHandle:set.files[r->file]
                             sourceHandleOffset:r->source_offset];
                    }
                }
                @try {
                    for (; submitted < count; ++submitted)
                        [commands[submitted] commit];
                } @finally {
                    // Drain all writers before any destination can be recycled,
                    // including when another command failed or was cancelled.
                    for (size_t i = 0; i < submitted; ++i)
                        [commands[i] waitUntilCompleted];
                }
                for (size_t i = 0; i < submitted; ++i) {
                    if (commands[i].status != MTLIOStatusComplete)
                        return apx_mlx_io_fail(commands[i].error.localizedDescription.UTF8String
                                               ?: "Metal I/O command did not complete");
                }
                return 0;
            } @catch (NSException *e) {
                return apx_mlx_io_fail(e.reason.UTF8String);
            }
        }
        return apx_mlx_io_fail("Metal I/O requires macOS 13 or newer");
    }
}
