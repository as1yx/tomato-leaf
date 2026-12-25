import os
import urandom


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
        self.session = '%08x%08x' % (urandom.getrandbits(32), urandom.getrandbits(32))
        self.timing_count = 0

    def leaf_id(self):
        try:
            with open(self.root + '/sample.txt') as stream:
                return stream.readline().strip()[:64]
        except OSError:
            return ''

    def append(self, name, header, row):
        try:
            os.mkdir(self.directory)
        except OSError:
            pass  # Opening the path below reports any real write error.
        path = self.directory + '/' + name
        try:
            empty = os.stat(path)[6] == 0
        except OSError:
            empty = True
        with open(path, 'a') as stream:
            if empty:
                stream.write(header)
            stream.write(','.join(csv_field(value) for value in row) + '\n')

    def sample(self, seconds, metrics, health, model, latency):
        key = (self.session, seconds)
        self.append('measurements.csv', MEASUREMENT_HEADER,
                    key + (metrics['leaf_px'], metrics['green_px'], metrics['green_pct']))
        self.append('predictions.csv', PREDICTION_HEADER,
                    key + (self.leaf_id(), health['label'], health['score_unhealthy'],
                           model.threshold if model else None, model.version if model else None,
                           latency, health['status'], metrics['status']))

    def timing(self, seconds, latency):
        if self.timing_count < 30:
            index = self.timing_count + 1
            self.append('timing.csv', TIMING_HEADER, (self.session, index, seconds, latency))
            self.timing_count = index
