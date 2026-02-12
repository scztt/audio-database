// AudioDB — SuperCollider interface for audiodb OSC server
//
// Usage:
//   a = AudioDB.new;                      // connect to default server
//   a = AudioDB("myProject", port: 57141); // named instance
//
//   // Query: single model (default: vggish, 2s, average)
//   a.similar("/path/to/sound.wav", 3.5, { |results|
//       results.do { |r| r.postln };
//   });
//
//   // Query: specify model/scale/mode
//   a.similar("/path/to/sound.wav", 3.5, { |results| ... },
//       model: \mel, scale: "6s", mode: \concat2);
//
//   // Fused search (both vggish + mel)
//   a.fused("/path/to/sound.wav", 3.5, { |results| ... });
//   a.fused("/path/to/sound.wav", 3.5, { |results| ... },
//       weight: 0.7);  // 0.7 vggish, 0.3 mel
//
//   // Interpolation
//   a.interpolate("/path/a.wav", 1.0, "/path/b.wav", 2.0, { |results|
//       results.do { |r|
//           "step % t=% : % @%".format(r.step, r.t, r.file, r.start).postln;
//       };
//   });
//
//   // Random sounds
//   a.random(10, { |results| ... });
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
    var resultBuf, interpBuf;

    *new { |name="audiodb", port=57140, replyPort|
        ^super.newCopyArgs(name, port, replyPort ?? { NetAddr.langPort }).init;
    }

    init {
        addr = NetAddr("127.0.0.1", port);
        resultBuf = List.new;
        interpBuf = List.new;
        verbose = true;
        this.prRegisterResponders;
    }

    free {
        responders.do(_.free);
        responders = nil;
    }

    // --- Queries ---

    similar { |path, time=0, callback, topK=10, model="vggish", scale="2s", mode="average"|
        // Query: what sounds like this file at this time?
        // Works with any file — analyzes on-the-fly if needed.
        onResult = callback;
        addr.sendMsg('/query/by_file', path, time, model, scale, mode, topK);
    }

    fused { |path, time=0, callback, topK=10, weight=0.5, scale="2s", mode="average", poolK=75|
        // Fused search across vggish + mel.
        // weight: vggish weight (mel = 1 - weight).
        onResult = callback;
        addr.sendMsg('/query/fused', path, time, weight, scale, mode, poolK, topK);
    }

    random { |count=10, callback, model="vggish", scale="2s", mode="average"|
        onResult = callback;
        addr.sendMsg('/query/random', count, model, scale, mode);
    }

    // --- Interpolation ---

    interpolate { |fileA, timeA, fileB, timeB, callback,
        steps=20, weight=0.5, scale="2s", mode="average"|
        // Interpolate between two sounds.
        // Returns AudioDBInterpResult objects with step and t fields.
        var doneresp;
        interpBuf.clear;
        doneresp = OSCFunc({ |msg|
            var count = msg[1];
            var results = interpBuf.copy;
            interpBuf.clear;
            if(verbose) {
                "AudioDB: interpolation done — % steps".format(count).postln;
            };
            callback.value(results);
            doneresp.free;
        }, '/interpolate/done');
        addr.sendMsg('/interpolate', fileA, timeA, fileB, timeB,
            steps, weight, scale, mode);
    }

    // --- Info ---

    stats { |callback|
        // Get index stats: per-index vector/file counts.
        var resp, indexBuf;
        indexBuf = List.new;
        resp = OSCFunc({ |msg|
            var nIndexes = msg[1];
            callback.value(nIndexes, indexBuf.copy);
            indexBuf.clear;
            resp.free;
        }, '/stats/done');
        OSCFunc({ |msg|
            var name = msg[1], nVectors = msg[2], nFiles = msg[3], dim = msg[4];
            indexBuf.add((name: name, nVectors: nVectors, nFiles: nFiles, dim: dim));
        }, '/stats/index').oneShot_(false);
        addr.sendMsg('/stats');
    }

    // --- Admin ---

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
            var status = msg[1], nVectors = msg[2], nBuilt = msg[3];
            if(verbose) {
                "AudioDB: built % indexes, % total vectors".format(nBuilt, nVectors).postln;
            };
            callback.value(nVectors, nBuilt);
            doneresp.free;
        }, '/build_index/done');
        addr.sendMsg('/build_index', folder);
    }

    reload { |callback|
        var resp;
        resp = OSCFunc({ |msg|
            var nIndexes = msg[1], nVectors = msg[2];
            if(verbose) {
                "AudioDB: reloaded — % indexes, % vectors".format(nIndexes, nVectors).postln;
            };
            callback.value(nIndexes, nVectors);
            resp.free;
        }, '/reload/done');
        addr.sendMsg('/reload');
    }

    // --- Convenience ---

    // Play the top match (fused by default)
    playFused { |path, time=0, topK=1, weight=0.5|
        this.fused(path, time, { |results|
            if(results.size > 0) {
                var r = results[0];
                "Playing: % @%s (score: %)".format(r.file, r.start, r.score).postln;
                r.play;
            };
        }, topK, weight);
    }

    // Play the top match (single model)
    playSimilar { |path, time=0, topK=1, model="vggish"|
        this.similar(path, time, { |results|
            if(results.size > 0) {
                var r = results[0];
                "Playing: % @%s (score: %)".format(r.file, r.start, r.score).postln;
                r.play;
            };
        }, topK, model);
    }

    // --- Internal ---

    prRegisterResponders {
        responders = [
            // Search results: /result <file> <start> <end> <score>
            OSCFunc({ |msg|
                var file = msg[1], start = msg[2], end = msg[3], score = msg[4];
                resultBuf.add(AudioDBResult(file, start, end, score));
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

            // Interpolation results: /interpolate/result <step> <t> <file> <start> <end> <score>
            OSCFunc({ |msg|
                var step = msg[1], t = msg[2];
                var file = msg[3], start = msg[4], end = msg[5], score = msg[6];
                interpBuf.add(AudioDBInterpResult(step, t, file, start, end, score));
            }, '/interpolate/result'),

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
            }, '/build_index/progress'),
        ];
    }

    // --- Class methods for server management ---

    *serverStart { |name="audiodb", port=57140, replyPort=57120, soundsRoot|
        "Starting audiodb server '%'...".format(name).postln;
        "audiodb server start --name % --port % --reply-port % --sounds-root %"
            .format(name, port, replyPort, soundsRoot)
            .unixCmd;
    }

    *serverStop { |name="audiodb"|
        "Stopping audiodb server '%'...".format(name).postln;
        "audiodb server stop --name %".format(name).unixCmd;
    }

    *serverStatus { |name="audiodb"|
        "audiodb server status --name %".format(name).unixCmd;
    }

    *serverList {
        "audiodb server list".unixCmd;
    }
}


AudioDBResult {
    var <file, <start, <end, <score;

    *new { |file, start, end, score|
        ^super.newCopyArgs(file, start, end, score);
    }

    printOn { |stream|
        stream << "AudioDBResult(% @%-% score=%)".format(
            file.basename, start.round(0.01), end.round(0.01), score.round(0.0001)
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


AudioDBInterpResult : AudioDBResult {
    var <step, <t;

    *new { |step, t, file, start, end, score|
        ^super.newCopyArgs(file, start, end, score).initInterp(step, t);
    }

    initInterp { |aStep, aT|
        step = aStep;
        t = aT;
    }

    printOn { |stream|
        stream << "AudioDBInterpResult(step=% t=% % @%-% score=%)".format(
            step, t.round(0.01), file.basename,
            start.round(0.01), end.round(0.01), score.round(0.0001)
        );
    }
}
