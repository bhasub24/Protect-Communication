import os
from torch.utils.tensorboard import SummaryWriter

class Logger:
    def __init__(self, logdir):
        self.logdir = logdir
        self.ab = self._create_writer('AB')
        self.bob = self._create_writer('Bob')
        self.eve = self._create_writer('Eve')
        self.rand = self._create_writer('random')

    def _create_writer(self, name):
        return SummaryWriter(os.path.join(self.logdir, name))

    def log_train(self, loss_ab, loss_b, loss_e, step):
        """Log training losses for AB, Bob, Eve."""
        self.ab.add_scalar('loss', loss_ab, step)
        self.bob.add_scalar('loss', loss_b, step)
        self.eve.add_scalar('loss', loss_e, step)

    def log_accuracy(self, acc_b, acc_e, step):
        """Log accuracies for Bob, Eve, and a random baseline."""
        self.bob.add_scalar('accuracy', acc_b, step)
        self.eve.add_scalar('accuracy', acc_e, step)
        self.rand.add_scalar('accuracy', 0.5, step)