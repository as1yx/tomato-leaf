import os


MEASUREMENT_HEADER = 'session,elapsed_s,leaf_px,green_px,green_pct\n'
PREDICTION_HEADER = ('session,elapsed_s,leaf_id,label,score_unhealthy,threshold,'
                     'model_version,latency_ms,status,framing_status\n')
TIMING_HEADER = 'session,frame,elapsed_s,latency_ms\n'


def csv_field(value):
    if value is None:
        return ''
    if isinstance(value, float):
        return '%.6f' % value
    value = str(value).replace('\r', ' ').replace('\n', ' ')
    return '"' + value.replace('"', '""') + '"' if ',' in value or '"' in value else value


class Logger:
    def __init__(self, root):
        self.root = root
        self.directory = root + '/logs'
        self.session = None
        self.timing_rows = []
        self.timing_count = 0

    def prepare_session(self):
        if self.session is not None:
            return
        try:
            os.mkdir(self.directory)
        except OSError:
            pass
        sequence_path = self.directory + '/session_sequence.txt'
        last = 0
        try:
            with open(sequence_path) as stream:
                for line in stream:
                    try:
                        last = max(last, int(line.strip()))
                    except ValueError:
                        pass
        except OSError as error:
            if not error.args or error.args[0] != 2:
                raise
        next_id = last + 1
        with open(sequence_path, 'a') as stream:
            stream.write('\n%d\n' % next_id)
        self.session = 'run-%06d' % next_id

    def leaf_id(self):
        try:
            with open(self.root + '/sample.txt') as stream:
                return stream.readline().strip()[:64]
        except OSError:
            return ''

    def append(self, name, header, rows):
        path = self.directory + '/' + name
        try:
            empty = os.stat(path)[6] == 0
        except OSError:
            empty = True
        payload = ''.join(','.join(csv_field(value) for value in row) + '\n' for row in rows)
        with open(path, 'a') as stream:
            stream.write((header if empty else '') + payload)

    def sample(self, seconds, metrics, health, model, latency):
        self.prepare_session()
        key = (self.session, seconds)
        self.append('measurements.csv', MEASUREMENT_HEADER,
                    [key + (metrics['leaf_px'], metrics['green_px'], metrics['green_pct'])])
        self.append('predictions.csv', PREDICTION_HEADER,
                    [key + (self.leaf_id(), health['label'], health['score_unhealthy'],
                            model.threshold if model else None, model.version if model else None,
                            latency, health['status'], metrics['status'])])
        self.flush_timing()

    def timing(self, seconds, latency):
        if self.timing_count < 30:
            self.timing_count += 1
            self.timing_rows.append((self.timing_count, seconds, latency))

    def flush_timing(self):
        if self.timing_rows:
            self.prepare_session()
            pending = self.timing_rows
            # An interrupted append may have written a prefix. Do not append the same rows twice.
            self.timing_rows = []
            self.append('timing.csv', TIMING_HEADER, [(self.session,) + row for row in pending])
