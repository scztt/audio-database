// AudioDB — SuperCollider interface for audiodb OSC server
//
// Usage:
//   a = AudioDB.new;                      // connect to default server
//   a = AudioDB("myProject", port: 57141); // named instance
//
//   // Query by file + time
//   a.similar("/path/to/sound.wav", 3.5, { |results|
//       results.do { |r| r.postln };
//   });
//
//   // Query by index ID (from a previous result)
//   a.byIndex(42, { |results| ... });
//
//   // Random sounds
//   a.random(10, { |results| ... });
//
//   // Add sounds to the live index
//   a.add("/path/to/new/recording.wav");
//   a.add("/path/to/folder/**/*.wav");
//
//   // Analyze a folder
//   a.analyze("/path/to/sounds/");
//
//   // Rebuild index
//   a.buildIndex("/path/to/sounds/");
//
//   // Server management
//   AudioDB.serverStart("myProject", port: 57141);
//   AudioDB.serverStop("myProject");
//   AudioDB.serverStatus("myProject");

AudioDB {
    var <name, <port, <replyPort;
    var <addr;
    var <responders;
    var <>onResult;  // callback: { |results| }
    var <>onError;   // callback: { |msg| }
    var <>onProgress; // callback: { |cur, total, msg| }
    var <>verbose;
    var resultBuf;

    *new { |name="audiodb", port=57140, replyPort|
        ^super.newCopyArgs(name, port, replyPort ?? { NetAddr.langPort }).init;
    }

    init {
        addr = NetAddr("127.0.0.1", port);
        resultBuf = List.new;
        verbose = true;
        this.prRegisterResponders;
    }

    free {
        responders.do(_.free);
        responders = nil;
    }

    // --- Queries ---

    similar { |path, time=0, callback, topK=10, skipSame=1|
        // Query: what sounds like this file at this time?
        // Works with any file — analyzes on-the-fly if needed.
        onResult = callback;
        addr.sendMsg('/query/by_file', path, time, topK, skipSame);
    }

    byIndex { |indexId, callback, topK=10|
        // Query by a vector's index ID (from a previous result).
        onResult = callback;
        addr.sendMsg('/query/by_index', indexId, topK);
    }

    byVector { |floatArray, callback, topK=10|
        // Query by raw 128-dim feature vector.
        onResult = callback;
        addr.sendMsg(*(['/query/by_vector'] ++ floatArray.asArray ++ [topK]));
    }

    random { |count=10, callback|
        onResult = callback;
        addr.sendMsg('/query/random', count);
    }

    stats { |callback|
        // Get index stats: [nVectors, nFiles, indexType]
        var resp;
        resp = OSCFunc({ |msg|
            var nVectors = msg[1], nFiles = msg[2], indexType = msg[3];
            callback.value(nVectors, nFiles, indexType);
            resp.free;
        }, '/stats/reply');
        addr.sendMsg('/stats');
    }

    // --- Admin ---

    add { |globOrPath, callback|
        // Add a file or glob to the live index (analyze + index).
        var doneresp;
        doneresp = OSCFunc({ |msg|
            var status = msg[1], nAdded = msg[2], nTotal = msg[3];
            if(verbose) {
                "AudioDB: added % vectors (total: %)".format(nAdded, nTotal).postln;
            };
            callback.value(nAdded, nTotal);
            doneresp.free;
        }, '/add/done');
        addr.sendMsg('/add', globOrPath);
    }

    analyze { |folder, callback|
        var doneresp;
        doneresp = OSCFunc({ |msg|
            var status = msg[1], analyzed = msg[2], total = msg[3];
            if(verbose) {
                "AudioDB: analyzed %/%".format(analyzed, total).postln;
            };
            callback.value(analyzed, total);
            doneresp.free;
        }, '/analyze/done');
        addr.sendMsg('/analyze', folder);
    }

    buildIndex { |folder, callback|
        var doneresp;
        doneresp = OSCFunc({ |msg|
            var status = msg[1], nVectors = msg[2], nFiles = msg[3];
            if(verbose) {
                "AudioDB: index built — % vectors, % files".format(nVectors, nFiles).postln;
            };
            callback.value(nVectors, nFiles);
            doneresp.free;
        }, '/build_index/done');
        addr.sendMsg('/build_index', folder);
    }

    reload { |callback|
        var resp;
        resp = OSCFunc({ |msg|
            var nVectors = msg[1], nFiles = msg[2];
            if(verbose) {
                "AudioDB: reloaded — % vectors, % files".format(nVectors, nFiles).postln;
            };
            callback.value(nVectors, nFiles);
            resp.free;
        }, '/reload/done');
        addr.sendMsg('/reload');
    }

    // --- Convenience ---

    // Play the top match
    playSimilar { |path, time=0, topK=1|
        this.similar(path, time, { |results|
            if(results.size > 0) {
                var r = results[0];
                "Playing: % @%s (score: %)".format(r.file, r.start, r.score).postln;
                Buffer.read(Server.default, r.file, r.start * Server.default.sampleRate, (r.end - r.start) * Server.default.sampleRate, { |buf|
                    { PlayBuf.ar(buf.numChannels, buf, doneAction: 2) }.play;
                });
            };
        }, topK);
    }

    // --- Internal ---

    prRegisterResponders {
        responders = [
            OSCFunc({ |msg|
                var rank = msg[1], score = msg[2], file = msg[3];
                var start = msg[4], end = msg[5], indexId = msg[6];
                resultBuf.add(AudioDBResult(rank, score, file, start, end, indexId));
            }, '/result'),

            OSCFunc({ |msg|
                var count = msg[1];
                var results = resultBuf.copy;
                resultBuf.clear;
                if(verbose) {
                    "AudioDB: % results".format(count).postln;
                };
                onResult.value(results);
            }, '/result/done'),

            OSCFunc({ |msg|
                var errorMsg = msg[1];
                if(verbose) {
                    "AudioDB error: %".format(errorMsg).postln;
                };
                onError.value(errorMsg);
            }, '/error'),

            OSCFunc({ |msg|
                var cur = msg[1], total = msg[2], info = msg[3];
                onProgress.value(cur, total, info);
            }, '/analyze/progress'),

            OSCFunc({ |msg|
                var cur = msg[1], total = msg[2], info = msg[3];
                onProgress.value(cur, total, info);
            }, '/add/progress'),

            OSCFunc({ |msg|
                var cur = msg[1], total = msg[2], info = msg[3];
                onProgress.value(cur, total, info);
            }, '/build_index/progress'),
        ];
    }

    // --- Class methods for server management ---

    *serverStart { |name="audiodb", port=57140, replyPort=57120, indexDir="data", config="config.toml"|
        "Starting audiodb server '%'...".format(name).postln;
        "audio-db server start --name % --port % --reply-port % --index-dir % --config %"
            .format(name, port, replyPort, indexDir, config)
            .unixCmd;
    }

    *serverStop { |name="audiodb"|
        "Stopping audiodb server '%'...".format(name).postln;
        "audio-db server stop --name %".format(name).unixCmd;
    }

    *serverStatus { |name="audiodb"|
        "audio-db server status --name %".format(name).unixCmd;
    }

    *serverList {
        "audio-db server list".unixCmd;
    }
}


AudioDBResult {
    var <rank, <score, <file, <start, <end, <indexId;

    *new { |rank, score, file, start, end, indexId|
        ^super.newCopyArgs(rank, score, file, start, end, indexId);
    }

    printOn { |stream|
        stream << "AudioDBResult(#% score=% %  @%-%)".format(
            rank, score.round(0.0001), file.basename, start, end
        );
    }

    // Load this result as a Buffer
    asBuffer { |server, action|
        server = server ?? Server.default;
        var dur = end - start;
        ^Buffer.read(server, file, start * server.sampleRate, dur * server.sampleRate, action);
    }

    // Play this result
    play { |server|
        this.asBuffer(server, { |buf|
            { PlayBuf.ar(buf.numChannels, buf, doneAction: 2) }.play(server);
        });
    }
}
