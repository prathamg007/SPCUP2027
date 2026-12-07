function process_round1(video, reference, outDir, metadata, pythonExe)
%PROCESS_ROUND1  Round 1 processing script, MATLAB entry point.
%
%   process_round1(VIDEO, REFERENCE) runs the ChromaPulse pipeline on the video file
%   VIDEO with the reference signal REFERENCE and writes the Round 1 files
%   (Round1_Baseline_None.mat, target_video.mp4, reference_signal.csv,
%   processed_output.csv, summary.json) into the folder Round1_Baseline.
%
%   process_round1(VIDEO, REFERENCE, OUTDIR, METADATA) writes into OUTDIR and stores the
%   acquisition metadata of the YAML file METADATA in the params structure.
%
%   process_round1(VIDEO, REFERENCE, OUTDIR, METADATA, PYTHONEXE) uses the Python
%   interpreter PYTHONEXE instead of the one found on the system path.
%
%   The processing pipeline is implemented in Python (process_round1.py, which must lie in
%   the same folder as this file); this function calls it and reports its exit status.

    if nargin < 3 || isempty(outDir)
        outDir = 'Round1_Baseline';
    end
    if nargin < 5 || isempty(pythonExe)
        pythonExe = 'python';
    end
    script = fullfile(fileparts(mfilename('fullpath')), 'process_round1.py');
    command = sprintf('"%s" "%s" "%s" --reference "%s" --out "%s"', ...
                      pythonExe, script, video, reference, outDir);
    if nargin >= 4 && ~isempty(metadata)
        command = sprintf('%s --metadata "%s"', command, metadata);
    end
    status = system(command);
    if status ~= 0
        error('process_round1:failed', 'The processing pipeline returned status %d.', status);
    end
end
