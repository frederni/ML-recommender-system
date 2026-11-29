# >>>>> IMPORTS
import os
import torch
import importlib
import functools
import logging
import pickle
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from typing import Tuple, Any, Iterable, Union
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from datetime import datetime
from dataclasses import dataclass
from itertools import chain, islice
import utils.metrics as metric
import matplotlib
import matplotlib.pyplot as plt

importlib.reload(metric)  # To caputre changes in metrics module
matplotlib.use("Agg")  # Backend for SSH runs


# <<<<< IMPORTS


# >>>>> PREPROCESSING
def load_min_data(filename: Union[str, Iterable]):
    """Helper to load minimzed datasets with only 2000 samples, for testing"""
    dfs = []
    if isinstance(filename, str):
        filename = [filename]
    for fn in filename:
        df = pd.read_csv(fn, dtype={"article_id": str})
        # All min-datasets have an index column which has to be dropped:
        dfs.append(df.drop(df.columns[0], axis=1))
    return dfs


def clean_customer_data(df: pd.DataFrame):
    """Helper to remove NAs from Age and use of consistent labeling"""
    df = df.dropna(subset=["age"])
    df.loc[
        ~df["fashion_news_frequency"].isin(["Regularly", "Monthly"]),
        "fashion_news_frequency",
    ] = "None"
    return df


def clean_article_data(df):
    """Helper that maps index group number `26' to 0 for easier
    label encoding"""
    df.loc[df["index_group_no"] == 26, "index_group_no"] = 0
    return df


# <<<<< PREPROCESSING

# >>>>> DATA LOADING


class Data_HM(Dataset):
    """This is the general HM Dataset class whose children are train-dataset
    and validation-dataset

    Args:
        Dataset: Abstract Dataset class from pyTorch
    """

    def __init__(
        self,
        total_cases: int,
        portion_negatives: float,
        df_transactions: pd.DataFrame,
        batch_size: int,
        train_portion: Union[float, None] = None,
        test_portion: Union[float, None] = None,
        transform: Any = None,
        target_transform: Any = None,
    ) -> None:
        super().__init__()
        if train_portion is None:
            if test_portion is None:
                raise ValueError(
                    "Both train portion and test portion cannot be None."
                    )
            train_portion = 1 - test_portion
        self.batch_size = batch_size
        self.df_id, self.le_cust, self.le_art = self.generate_dataset(
            total_cases, portion_negatives, df_transactions
        )
        self.train_portion = train_portion
        self.train, self.val = self.split_dataset()
        self.transform, self.target_transform = transform, target_transform

    def generate_dataset(
        self, total_cases: int, portion_negatives: float,
        df_transactions: pd.DataFrame
    ) -> Tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
        """Produce DataFrames for positive labels and generated negatives

        Args:
            total_cases (int): Total number of transactions
            portion_negatives (float): The portion of the `total_cases` that
                                    should be negative. Balanced 0/1 when 0.5
            df_transactions (pd.DataFrame): Transactions to pull
                                    samples/generate samples from

        Returns:
            Tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
                * DataFrame on form (customer, article, label) where
                    the IDs are label-encoded,
                * Customer and article LabelEncoder objects
        """
        assert (
            0 <= portion_negatives <= 1
        ), r"portion negatives must be a float between 0%=0.0 and 100%=1.0!"
        if total_cases is None:
            # Defaults to using all cases
            total_cases = len(df_transactions)
        n_positive = round(total_cases * (1 - portion_negatives))
        n_negative = total_cases - n_positive

        df_positive = (
            df_transactions
            .sample(n=n_positive)
            .reset_index(drop=True)
            )
        df_positive = df_positive[["customer_id", "article_id"]]
        df_positive["label"] = 1

        # Sampling negative labels:
        #   We select a random combination of `customer_id`, `article_id`,
        #   and ensure that this is not a true transaction.
        #   Then we make a 2-column dataframe on same form as `df_positive`

        df_np = df_transactions[["customer_id", "article_id"]].to_numpy()
        purchased = set(map(tuple, df_np))
        if n_negative and len(purchased) == (
            df_transactions["customer_id"].nunique() * df_transactions["article_id"].nunique()
        ):
            raise ValueError("Cannot sample negatives: every customer-article pair was purchased")
        negatives = []
        for i in range(n_negative):
            legit = False
            while not legit:
                sample = [
                    np.random.choice(df_np[:, col]) for col in
                    range(df_np.shape[1])
                ]
                # Checking if random sample actually exists:
                legit = tuple(sample) not in purchased
            negatives.append(sample)
        df_negative = pd.DataFrame(negatives, columns=["customer_id", "article_id"])
        df_negative = df_negative.astype(df_positive.dtypes.drop("label"))
        df_negative["label"] = 0
        # Return a shuffled concatenation of the two dataframes
        full_data = (
            pd.concat((df_positive, df_negative))
            .sample(frac=1)
            .reset_index(drop=True)
        )

        # Make label encodings of the IDs
        le_cust = LabelEncoder()
        le_art = LabelEncoder()
        le_cust.fit(full_data["customer_id"])
        le_art.fit(full_data["article_id"])
        cust_encode = le_cust.transform(full_data["customer_id"])
        art_encode = le_art.transform(full_data["article_id"])
        return (
            pd.DataFrame(
                data={
                    "customer_id": cust_encode,
                    "article_id": art_encode,
                    "label": full_data["label"].astype(np.uint8),
                }
            ),
            le_cust,
            le_art,
        )

    def __len__(self):
        return len(self.df_id.index)

    def __getitem__(self, idx):
        row = self.df_id.iloc[idx, :-1].to_numpy(dtype=np.int64, copy=True)
        label = int(self.df_id.iloc[idx, -1])
        if self.transform:
            row = self.transform(row)
        if self.target_transform:
            label = self.target_transform(label)
        return row, label

    def split_dataset(self):
        """Split full data to train and validation Subset-objects

        Returns:
            Tuple[Subset, Subset]: Train and validation subsets
        """
        pair_ids = self.df_id.groupby(["customer_id", "article_id"], sort=False).ngroup().to_numpy()
        n_pairs = int(pair_ids.max()) + 1 if len(pair_ids) else 0
        pair_order = torch.randperm(n_pairs).numpy()
        in_train = np.zeros(n_pairs, dtype=bool)
        in_train[pair_order[:int(n_pairs * self.train_portion)]] = True
        mask = in_train[pair_ids]
        return (torch.utils.data.Subset(self, np.flatnonzero(mask)),
                torch.utils.data.Subset(self, np.flatnonzero(~mask)))

    def get_data_from_subset(self, subset: torch.utils.data.Subset):
        """Retrieve data from Subset object directly"""
        return subset.dataset.df_id.iloc[subset.indices]

    def get_DataLoader(self, trainDL: bool = True):
        """Retrieve DataLoader object for either train or validation set.

        Args:
            trainDL (bool, optional): Flag to determine which set to load.
            Defaults to True.

        Returns:
            DataLoader: Torch DataLoader
        """
        subset = self.train if trainDL else self.val
        return DataLoader(dataset=subset, batch_size=self.batch_size)


class Data_HM_Complete(Data_HM):
    def __init__(
        self,
        total_cases: int,
        portion_negatives: float,
        df_transactions: pd.DataFrame,
        batch_size: int,
        train_portion: Union[float, None] = None,
        test_portion: Union[float, None] = None,
        transform: Any = None,
        target_transform: Any = None,
        random_seed: int = None,
    ) -> None:
        self.random_seed = random_seed
        super().__init__(
            total_cases,
            portion_negatives,
            df_transactions,
            batch_size,
            train_portion,
            test_portion,
            transform,
            target_transform,
        )

    def generate_dataset(
        self, total_cases: int, portion_negatives: float,
        df_transactions: pd.DataFrame
    ) -> Tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
        logging.debug("Entered child `generate_dataset` method (expected)")
        # NB: Overrides parent method but returns the same info ...
        if self.random_seed is not None:
            np.random.seed(self.random_seed)
            logging.debug(f"Seed set to {self.random_seed}")
        df_transactions = df_transactions[
            ["customer_id", "article_id"]
        ]  # This object has the same behavior as df_positive
        customers = df_transactions["customer_id"].unique()
        articles = df_transactions["article_id"].unique()
        n_positive = round(total_cases * (1 - portion_negatives))
        n_negative = total_cases - n_positive  # mu inferred implicitly

        logging.debug(f"Sampling {n_positive} positives from dataframe")
        # Lazy evalution: if we have to sample 99% of the data,
        # we just take everything
        if n_positive < 0.99 * len(df_transactions):
            positive_samples = df_transactions.sample(
                n=n_positive, replace=False
                )
        else:
            positive_samples = df_transactions

        logging.debug(f"Generating {n_negative} random negative samples")
        samples = pd.DataFrame(
            {
                "customer_id": np.random.choice(
                    customers, size=n_negative, replace=True
                ),
                "article_id": np.random.choice(
                    articles, size=n_negative, replace=True
                ),
            }
        )
        logging.debug("Merging samples in order to remove false negatives")
        samples = pd.merge(
            samples,
            df_transactions,
            on=["customer_id", "article_id"],
            how="outer",
            indicator=True,
        )
        logging.debug("Indexing out false negatives")
        samples = samples.loc[samples["_merge"] == "left_only"].drop(
            "_merge", axis=1
            )

        positive_samples["label"] = 1
        samples["label"] = 0

        logging.debug(
            "Added labels. Now: concat of positive and negative plus a shuffle\
                of all data"
        )
        samples = (
            pd.concat((positive_samples, samples)).sample(frac=1).reset_index(
                drop=True)
        )

        customers_in_sample = samples["customer_id"].unique()
        articles_in_sample = samples["article_id"].unique()

        le_cust = LabelEncoder()
        le_art = LabelEncoder()
        logging.debug("Fitting label encoders")
        le_cust.fit(customers_in_sample)
        le_art.fit(articles_in_sample)

        # Doing as much as possible in-place here:
        logging.debug("Transforming IDs to label-encoded IDs")
        samples["customer_id"] = le_cust.transform(samples["customer_id"])
        samples["article_id"] = le_art.transform(samples["article_id"])
        samples["label"] = samples["label"].astype(
            np.uint8
        )  # Just to reproduce parent method...
        logging.info("Done generating data!")
        return (
            samples,
            le_cust,
            le_art,
        )


# <<<<< DATA LOADING


# >>>>> MODEL DEFINITINON AND TRAINING


class HM_model(torch.nn.Module):
    """Baseline HM model"""

    def __init__(
        self,
        num_customer,
        num_articles,
        embedding_size,
        bias_nodes: bool = True,
        sparse: bool = False,
    ):
        super(HM_model, self).__init__()
        self.customer_embed = torch.nn.Embedding(
            num_embeddings=num_customer, embedding_dim=embedding_size,
            sparse=sparse
        )
        self.art_embed = torch.nn.Embedding(
            num_embeddings=num_articles, embedding_dim=embedding_size,
            sparse=sparse
        )
        # Unit-variance embeddings give a dot product with std sqrt(width).
        # Scale the initialization so the sigmoid starts in its useful range.
        torch.nn.init.normal_(self.customer_embed.weight, std=embedding_size ** -0.25)
        torch.nn.init.normal_(self.art_embed.weight, std=embedding_size ** -0.25)
        if not bias_nodes:  # Default is that we DO have biases
            # They're added lienarly so this should give no effect
            self.customer_bias = lambda row: 0
            self.article_bias = lambda row: 0
        else:
            self.customer_bias = torch.nn.Embedding(
                num_customer, 1, sparse=sparse)
            self.article_bias = torch.nn.Embedding(
                num_articles, 1, sparse=sparse)
            torch.nn.init.zeros_(self.customer_bias.weight)
            torch.nn.init.zeros_(self.article_bias.weight)

    def forward(self, customer_row, article_row):
        """The forward pass used in model training (matrix factorization)

        Args:
            customer_row (Tensor): Tensor of (batch of) customer row(s)
            article_row (Tensor): Tensor of (batch of) article row(s)

        Returns:
            Tensor: Activation of U@V^T + B_u + B_v
        """
        customer_embed = self.customer_embed(customer_row)

        art_embed = self.art_embed(article_row)
        # dot_prod_old = torch.sum(torch.mul(customer_embed, art_embed), 1)
        dot_prod = (customer_embed * art_embed).sum(dim=1, keepdim=True)
        # Add bias nodes to model:
        dot_prod = (
            dot_prod + self.customer_bias(customer_row) +
            self.article_bias(article_row)
        )
        return torch.sigmoid(dot_prod)


class HM_Extended(HM_model):
    """Model class extending the information used in learning process"""

    def __init__(
        self,
        num_customer,
        num_articles,
        num_age,
        num_idxgroup,
        num_garmentgroup,
        embedding_size,
        bias_nodes: bool = True,
        sparse: bool = False,
    ):
        super().__init__(
            num_customer, num_articles, embedding_size, bias_nodes
            )
        del self.art_embed  # For model loading compatibility
        self.article_embed = torch.nn.Embedding(
            num_articles, embedding_size, sparse=sparse
        )
        self.age_embed = torch.nn.Embedding(num_age, embedding_size)
        self.indexgroup_embed = torch.nn.Embedding(
            num_idxgroup, embedding_size
            )
        self.garmentgroup_embed = torch.nn.Embedding(
            num_garmentgroup, embedding_size
            )

        self.article_MLP = torch.nn.Linear(embedding_size * 3, embedding_size)
        self.customer_MLP = torch.nn.Linear(embedding_size * 2, embedding_size)
        if bias_nodes:
            # The two sigmoid towers start near 0.5 per component, so their
            # dot product starts near width / 4 even with independent inputs.
            torch.nn.init.constant_(self.customer_bias.weight, -embedding_size / 8)
            torch.nn.init.constant_(self.article_bias.weight, -embedding_size / 8)
        else:
            initial_activation = min(0.5, embedding_size ** -0.5)
            offset = np.log(initial_activation / (1 - initial_activation))
            torch.nn.init.constant_(self.customer_MLP.bias, offset)
            torch.nn.init.constant_(self.article_MLP.bias, offset)

    def article_transform(self, article, garment_group, index_group):
        """Concatenates each article embedding through its linear layer,
        activation is sigmoid"""
        embeds = (
            self.article_embed(article),
            self.indexgroup_embed(index_group),
            self.garmentgroup_embed(garment_group),
        )
        final_embedding = self.article_MLP(torch.cat(embeds, 1))
        return torch.sigmoid(final_embedding)

    def customer_transform(self, customer, age):
        """Concatenates each customer embedding through its linear layer,
        activation is sigmoid"""
        embeds = (self.customer_embed(customer), self.age_embed(age))
        final_embedding = self.customer_MLP(torch.cat(embeds, 1))
        return torch.sigmoid(final_embedding)

    def forward(self, row):
        """Forward pass for extended model, overrides parent method"""
        customer, article, age, garment_group, index_group = [
            row[:, i] for i in range(5)
        ]
        # Manipulate IDs to be zero-indexed, thus we don't need label encoders.
        age = torch.where(age > 0, age, 36)
        garment_group = garment_group - 1001
        index_group = index_group - 1
        age = age - 1
        customer_matrix = self.customer_transform(customer, age)
        article_matrix = self.article_transform(
            article, garment_group, index_group
            )
        biases = self.customer_bias(customer), self.article_bias(article)
        x = (customer_matrix * article_matrix).sum(1, keepdim=True)
        x = x + biases[0] + biases[1]
        return torch.sigmoid(x)


# Class method to HM_Extended
def _extend_row_data(
    self: Data_HM,
    customer_rows: Iterable[str],
    article_rows: Iterable[str],
    customer_data=None,
    article_data=None,
) -> pd.DataFrame:
    """Adds the given customer/article rows to dataset-object (not in-place)

    Args:
        self (Data_HM): Main dataset object
        customer_rows (Iterable[str]): List of column names of customer info
        article_rows (Iterable[str]): List of column names of article info

    Returns:
        pd.DataFrame: Modified self.df_id with the additional info
    """
    df_ext = self.df_id[["customer_id", "article_id"]].copy()
    for key, fields, source, encoder, filename in (
        ("customer_id", customer_rows, customer_data, self.le_cust, "customers.csv"),
        ("article_id", article_rows, article_data, self.le_art, "articles.csv"),
    ):
        if not fields:
            continue
        if source is None:
            path = os.path.join("dataset", filename)
            if os.path.isfile(path):
                source = pd.read_csv(path, dtype={key: encoder.classes_.dtype})
            else:
                source, = load_kaggle_assets([filename])
        ids = pd.Series(encoder.inverse_transform(df_ext[key]), index=df_ext.index)
        metadata = source.set_index(key)
        for field in fields:
            df_ext[field] = ids.map(metadata[field])
    if "age" in df_ext:
        df_ext["age"] = df_ext["age"].fillna(36).clip(lower=1).astype(int)
    for field in ("garment_group_no", "index_group_no"):
        if field in df_ext:
            if df_ext[field].isna().any():
                raise ValueError(f"Missing {field} for one or more articles")
            df_ext[field] = df_ext[field].astype(int)
    df_ext["label"] = self.df_id["label"]
    return df_ext


@dataclass
class Hyperparameters:
    lr_rate: float = 1e-3
    weight_decay: str = 1e-4
    epochs: int = 20
    validation_frequency: int = 1
    optimizer: Any = torch.optim.Adam
    lossfnc: Any = torch.nn.BCELoss
    embedding_size: int = 500
    bias_nodes: bool = True
    save_loss: Union[bool, str] = True
    verbose: bool = False
    min_lr: float = 0.0  # For LR scheduler

    # These have no use if dataset is loaded from file
    dataset_cases: int = 2000
    dataset_portion_negatives: float = 0.9
    dataset_train_portion: float = 0.7
    dataset_batch_size: int = 5
    dataset_full: bool = False


def train_one_epoch(
    model: HM_model,
    data: Data_HM,
    epoch_num: int,
    optimizer,
    loss,
    verbose: bool = False,
    baseline: bool = True,
):
    """Trains a single epoch of Data_HM (or child) model

    Args:
        model (HM_model): HM_model class or child to HM_model.
        data (Data_HM): Dataset class, either Data_HM or a child class
        epoch_num (int): Which epoch this run is
        optimizer (_type_): Optimizer type from main call, usually Adam
        loss (_type_): Loss function, usually BCE
        verbose (bool, optional): Verbose flag, deprecated. Defaults to False.
        baseline (bool, optional): Baseline flag (training a little different
                                        for extended moel). Defaults to True.

    Returns:
        float: Total loss for current epoch
    """
    epoch_loss = 0
    device = next(model.parameters()).device
    for item in data.get_DataLoader(trainDL=True):
        item = tuple(t.to(device) for t in item)
        row, label = item
        if not baseline:
            row = row.int()  # For ext. model
        optimizer.zero_grad()
        if not baseline:
            pred = model(row)
        else:
            pred = model(row[:, 0], row[:, 1])
        loss_value = loss(pred.view(-1), label.to(pred.dtype))
        loss_value.backward()
        optimizer.step()
        epoch_loss += loss_value.item() * label.numel()
    if verbose:
        logging.info(f"\t| Training loss for epoch\
            {epoch_num+1}: {epoch_loss}")
    return epoch_loss / len(data.train)


def train(model, data, params, baseline: bool = True, plot_loss: bool = False):
    """Main training function for models

    Args:
        model (HM_model | HM_Extended): Model class to train
        data (Data_HM | Data_HM_Complete): Dataset class to use
        params (Hyperparameters): Hyperparameter container
                (and also some other settings)
        baseline (bool, optional): Baseline flag. Defaults to True.
        plot_loss (bool, optional): Flag to produce loss plots to disk or not.
                                    Defaults to False.

    Returns:
        float: Validation loss for the last (computed) epoch
    """
    device = next(model.parameters()).device
    if not len(data.train) or not len(data.val):
        raise ValueError("Training and validation both require at least one pair")
    # Uses binary cross entropy at the moment.
    loss_metric = params.lossfnc().to(device)
    if params.optimizer == "SparseAdam":
        # Does not have weight decay parameter
        optimizer = torch.optim.SparseAdam(
            model.parameters(), lr=params.lr_rate
        )
    else:
        optimizer = params.optimizer(
            model.parameters(), lr=params.lr_rate,
            weight_decay=params.weight_decay
        )

    # Adjust lr once model stops improving using scheduler
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, min_lr=params.min_lr
    )

    save_loss = params.save_loss
    if save_loss:
        train_losses = []
        valid_losses = []
        # `settings` just contains all hyperparameter info, to be able to
        # distinguish which models produce the loss plots when
        # running multiple at the same time
        settings = ",".join([str(v) for v in params.__dict__.values()])

    for epoch in tqdm(range(params.epochs)):
        model.train()
        dataloader_valid = data.get_DataLoader(trainDL=False)
        epoch_loss = train_one_epoch(
            model,
            data,
            epoch,
            optimizer,
            loss_metric,
            params.verbose,
            baseline,
        )
        if not epoch % params.validation_frequency:
            # Validate step
            model.eval()
            valid_loss = 0.0
            with torch.inference_mode():
                for row, label in dataloader_valid:
                    row, label = row.to(device), label.to(device)
                    pred = model(row) if not baseline else model(row[:, 0], row[:, 1])
                    loss = loss_metric(pred.view(-1), label.to(pred.dtype))
                    valid_loss += loss.item() * label.numel()
            valid_loss /= len(data.val)

            lr_scheduler.step(valid_loss)  # Update lr scheduler
            if params.verbose:
                logging.info(f"Provisory results for epoch {epoch+1}:")
                logging.info(
                    f"Loss for training set\t\
                         {epoch_loss}"
                )
                logging.info(
                    f"Loss for validation set\t\
                         {valid_loss}"
                )
            if save_loss:
                train_losses.append(epoch_loss)
                valid_losses.append(valid_loss)
    if save_loss:
        fn_append = save_loss if isinstance(save_loss, str) else ""
        save_dir = os.path.join("results", datetime.today().strftime(
            "%Y.%m.%d.%H.%M"
            ))
        if not os.path.isdir(save_dir):
            os.makedirs(save_dir)
        filename = (
            os.path.join(save_dir, f"losses_{fn_append}.csv")
            .replace("<", "")
            .replace(">", "")
        )
        np.savetxt(
            filename,
            np.transpose([train_losses, valid_losses]),
            delimiter=",",
        )
        logging.debug(f"Saved losses for this run to {filename}")
        if plot_loss:
            plot_loss_results(
                filename,
                save=f"{'b' if baseline else 'e'}_{settings}.pdf",
                baseline=baseline,
            )
            # # If you want to remove the csv files of the losses,
            # # you can call `os.remove(filename)` here
            # os.remove(filename)
    return valid_loss


def load_dataset_and_train(
    use_min_dataset: bool = False,
    persisted_dataset_path: Union[str, None] = None,
    save_model: Union[str, bool] = False,
    hyperparams=Hyperparameters(),
    transactions_path: str = "dataset/transactions_train.csv",
    baseline: bool = True,
):
    """This model loads the data files, database object and
    runs the train method. Will also save trained model"""

    # Load data
    df_c = df_a = None
    if use_min_dataset:
        df_c, df_a, df_t = load_min_data(
            [
                f"dataset_sample/{n}_min.csv"
                for n in ("customer", "articles", "transactions")
            ]
        )
        data = Data_HM_Complete(
            hyperparams.dataset_cases, hyperparams.dataset_portion_negatives, df_t,
            hyperparams.dataset_batch_size, train_portion=hyperparams.dataset_train_portion,
        )
    elif hyperparams.dataset_full:
        logging.debug("Creating full dataset object")
        df_t = pd.read_pickle(transactions_path)
        dataset_params = {
            "total_cases": hyperparams.dataset_cases,
            "portion_negatives": hyperparams.dataset_portion_negatives,
            "df_transactions": df_t,
            "train_portion": hyperparams.dataset_train_portion,
            "batch_size": hyperparams.dataset_batch_size,
        }
        data = Data_HM_Complete(**dataset_params)
        logging.debug("Full dataset object done!")
    elif persisted_dataset_path is None:
        df_t = pd.read_csv(transactions_path, dtype={"article_id": str})

        dataset_params = {
            "total_cases": hyperparams.dataset_cases,
            "portion_negatives": hyperparams.dataset_portion_negatives,
            "df_transactions": df_t,
            "train_portion": hyperparams.dataset_train_portion,
            "batch_size": hyperparams.dataset_batch_size,
        }
        data = Data_HM(**dataset_params)
        save_dataset_obj(
            data,
            "object_storage/dataset-" +
            f"{datetime.today().strftime('%Y.%m.%d.%H.%M')}.pckl",
        )
    else:
        data = read_dataset_obj(persisted_dataset_path)
        logging.debug("Read dataset successfully")

    model = load_model(
        baseline, data, hyperparams.embedding_size, hyperparams.bias_nodes,
        customer_data=df_c, article_data=df_a,
    )
    logging.debug("Created model sucessfully")
    last_valid_loss = train(model, data, hyperparams, baseline, plot_loss=True)
    if save_model:
        if isinstance(save_model, bool):
            save_model = datetime.today().strftime("%Y.%m.%d.%H.%M") + ".pth"
        if not os.path.isdir("models"):
            os.mkdir("models")
        torch.save(model.state_dict(), os.path.join("models", save_model))
    return last_valid_loss


def get_k_most_purchased(
    k: int,
    transactions_path: Union[str, pd.DataFrame],
    pass_as_df: bool = False,
    by_index_group: Union[bool, int] = False,
    bulk_index_group=None,
) -> np.ndarray:
    if isinstance(transactions_path, str):
        if transactions_path.endswith("pckl"):
            df = pd.read_pickle(transactions_path)
        else:
            df = pd.read_csv(transactions_path, dtype={"article_id": str})
    else:
        df = transactions_path
    if by_index_group is not False:
        if "index_group_no" not in df:
            df_articles, = load_kaggle_assets(["articles.csv"])
            df = df.merge(df_articles[["article_id", "index_group_no"]], on="article_id")
        if bulk_index_group is not None:
            return [get_k_most_purchased(k, df, by_index_group=group)
                    for group in bulk_index_group]
        df = df[df["index_group_no"] == by_index_group]

    return (
        df.groupby("article_id").size()
        .sort_values(ascending=False, kind="stable")
        .head(k)
        .index.values
    )


# <<<<< MODEL DEFINITION AND TRAINING

# >>>>> UTILITIES


def time_pd_vs_np(n_negative, df) -> Tuple[float, float]:
    """Compute time it takes to sample n_negative negative transactions

    Args:
        n_negative (int): Number of negative samples
        df (pd.DataFrame): Dataframe to sample from, requires columns
        'customer_id' and 'article_id'

    Returns:
        Tuple[float, float]: Time taken using Pandas objects (first value) and
        NumPy objects (second value)
    """
    import time

    start_pd = time.time()
    num_written = 0
    tmpStr = "customer_id,article_id\n"
    while num_written < n_negative:
        # Choose random customer and article
        selection = np.array(
            [
                df["customer_id"].sample().values,
                df["article_id"].sample().values,
            ]
        ).flatten()
        if not (
            (df["customer_id"] == selection[0]) & (
                df["article_id"] == selection[1]
                )).any():
            tmpStr += f"{selection[0]}, {selection[1]}\n"
            num_written += 1
    with open("tmp.csv", "w") as f:
        f.write(tmpStr)
    _ = pd.read_csv("tmp.csv")
    os.remove("tmp.csv")
    time_pd = time.time() - start_pd

    # Numpy method
    start_np = time.time()
    df_np = df[["customer_id", "article_id"]].to_numpy()
    neg_np = np.empty((n_negative, df_np.shape[1]), dtype="<U64")
    for i in range(n_negative):
        legit = False
        while not legit:
            sample = [np.random.choice(
                df_np[:, col]
            ) for col in range(df_np.shape[1])]
            legit = not (
                (df_np[:, 0] == sample[0]) & (df_np[:, 1] == sample[1])
            ).any()
        neg_np[i, :] = sample
    time_np = time.time() - start_np

    return time_pd, time_np


def plot_negative_sampling(
    start: int,
    stop: int,
    step: int = 1,
    filename: Union[str, None] = None,
    persist_data: bool = True,
    cont_from_checkpoint: bool = True,
) -> None:
    """Plot the outputs of `time_pd_vs_np` for different ranges of n_negative

    Args:
        start (int): Range of n_negative (inclusive)
        stop (int): Range of n_negative (exclusive)
        step (int, optional): Step in range of n_negative. Defaults to 1.
        filename (str | None, optional): Plot output file name, if None,
                                    does not save file. Defaults to None.
        persist_data (bool, optional): Serialization option to store each
                                        iterate's result. Defaults to True.
        cont_from_checkpoint (bool, optional): Reads previous runs and doesn't
                                recompute if done before. Defaults to True.
    """
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    import pickle

    xax = list(range(start, stop, step))

    if cont_from_checkpoint:
        with open("plotData.pckl", "rb") as f:
            plot_values = pickle.load(f)

        # Add empty list for keys not covered by checkpoint:
        computed = set([x_i for x_i in plot_values.keys()])
        to_add = set(xax) - computed
        for elem in to_add:
            plot_values[elem] = []

        # Skip those already computed
        xax = [x for x in xax if x not in computed]

    else:
        plot_values = {x_i: [] for x_i in xax}

    for n_negative in tqdm(xax):
        time_pd, time_np = time_pd_vs_np(n_negative)
        plot_values[n_negative].extend([time_pd, time_np])

        if persist_data:
            with open("plotData.pckl", "wb") as f:
                pickle.dump(plot_values, f)

    plt.plot(
        plot_values.keys(),
        plot_values.values(),
        label=[
            "pandas.DataFrame.sample implementation",
            "NumPy.random.choice implementation",
        ],
    )
    plt.legend()
    plt.xlabel("Number of negative (generated) samples")
    plt.ylabel("Time [s]")
    plt.title("Comparison between sampling methods time")
    if filename is not None:
        plt.savefig(f"{filename}.pdf")
    plt.show()


def save_dataset_obj(data: HM_model, dst: str) -> None:

    if not os.path.isdir(os.path.dirname(dst)):
        os.makedirs(os.path.dirname(dst))
    with open(dst, "wb") as f:
        pickle.dump(data, f)


def read_dataset_obj(src: str) -> Any:

    with open(src, "rb") as f:
        data = pickle.load(f)
    return data


def load_kaggle_assets(
    to_download: Union[Iterable[str], None] = None
) -> Iterable[pd.DataFrame]:
    """Downloads data from Kaggle competition, loads to Dataframes and deletes
    original files. Made due to low disk quota on server

    Args:
        to_download (list[str] | None, optional): List of files to download,
        if None will download all csv files. Defaults to None.

    Returns:
        list[pd.DataFrame]: Dataframes from downloaded files
    """
    logging.debug("Loading assets from Kaggle to Markov ...")
    from zipfile import ZipFile
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    if to_download is None:
        to_download = [
            "customers.csv", "transactions_train.csv", "articles.csv"
        ]
    pd_objects = []

    for i, file in enumerate(to_download):
        logging.debug(f"Downlodaing file {file}")
        api.competition_download_file(
            competition="h-and-m-personalized-fashion-recommendations",
            file_name=file
        )

        zf = ZipFile(f"{file}.zip")
        zf.extractall()
        zf.close()

        # Customers-file does not require dtype specification, the others do
        if file == "customers.csv":
            df = pd.read_csv(file)
        else:
            df = pd.read_csv(file, dtype={"article_id": str})
        pd_objects.append(df)
        # Remove files created from download now that it's loaded to memory
        os.remove(file)
        os.remove(f"{file}.zip")
        logging.debug(f"Sucessfully loaded and removed {file}")
    return pd_objects


def load_from_gdrive(gd_id: str, outpath: str = "tmp_model.pth") -> None:
    """Assumes you want to download a trained model from google drive (big!)"""
    import gdown

    gdown.download(id=gd_id, output=outpath)
    assert os.path.isfile(outpath), "Unable to fine downloaded file!"
    logging.debug(
        "Sucessfully downloaded pth file. Make sure to remove after loading" +
        " to memory"
    )
    return outpath


def load_model(
    baseline: bool,
    data: Data_HM,
    emb_sz: int = 500,
    bias: bool = True,
    sparse: bool = False,
    *,
    customer_data=None,
    article_data=None,
) -> object:
    """Based on baseline flag, retrieves model and ensures
    column types are correct.

    Args:
        baseline (bool): Baseline flag
        data (Data_HM): Original Dataset object (NB self.df_id can be
        modified when passed).
        emb_sz (int, optional): Embedding size, must match size in `data`.
        Defaults to 500.
        bias (bool, optional): Bias flags (include bias nodes or not).
        Defaults to True.
        sparse (bool, optional): Sparse property to model embeddings.
        Defaults to False

    Returns:
        object: HM_model or HM_Extended
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_cust = int(data.df_id["customer_id"].max()) + 1
    n_art = int(data.df_id["article_id"].max()) + 1
    if baseline:
        model = HM_model(
            n_cust, n_art, embedding_size=emb_sz, bias_nodes=bias,
            sparse=sparse
        ).to(device)
    else:
        additional_columns = {"age", "garment_group_no", "index_group_no"}
        if additional_columns == additional_columns.intersection(
            set(data.df_id.columns)
        ):
            logging.debug(
                "Dataset object is already extended, no need to download anew"
            )
        else:
            logging.debug("Transforming df_id to work for extended model")
            data.df_id = _extend_row_data(
                data, ["age"], ["garment_group_no", "index_group_no"],
                customer_data=customer_data, article_data=article_data,
            )
        # age/idxgroup/ggroup have to be the max instead of nunique
        n_age = max(36, int(data.df_id["age"].max()))
        n_idxgroup = int(data.df_id["index_group_no"].max())
        n_garmentgroup = int(data.df_id["garment_group_no"].max()) - 1000

        model = HM_Extended(
            num_customer=n_cust,
            num_articles=n_art,
            num_age=n_age,
            num_idxgroup=n_idxgroup,
            num_garmentgroup=n_garmentgroup,
            embedding_size=emb_sz,
            bias_nodes=bias,
        ).to(device)
    return model


def plot_loss_results(
    lossfile,
    which: str = "all",
    plot_title: bool = True,
    save: Union[str, None] = None,
    baseline: bool = True,
):
    """Generate plot of training and/or validation loss across trained epochs

    Args:
        lossfile (str): Path to csv file containing training
            and validation losses
        which (str, optional): Which plot to make (training, validation, all).
            Defaults to "all".
        plot_title (bool, optional): Title flag. Won't use any titles if False.
            Defaults to True.
        save (Union[str, None], optional): Destination path for plot.
            Won't save to disk of None. Defaults to None.
        baseline (bool, optional): Baseline flag
            (assumes model=='extended' if False). Defaults to True.
    """
    res = pd.read_csv(lossfile, header=None)
    plt.figure()
    if which != "validation":
        plt.plot(res[0], label="Training loss")
    if which != "training":
        plt.plot(res[1], label="Validation loss")
    plt.xlabel("Epoch number")
    plt.ylabel("Loss value")
    plt.legend()
    title = "Training and validation" if which == "all" else which.capitalize()
    title += f" loss for {'baseline' if baseline else 'extended'} model"
    if plot_title:
        plt.title(title)
    if save is not None:
        plt.savefig(save)
    else:
        plt.show()


def compare_hyperparameter_results(data: Iterable[str]):
    """Helper to plot the training loss for each run specified in `data`"""
    plt_calls = {}
    for results_fn in data:
        plt.xlabel("Epoch number")
        plt.ylabel("Loss value")
        res = pd.read_csv(results_fn, header=None)
        setting = results_fn[
            results_fn.find("_") + 1:
        ]  # Retrieves filename more or less
        variable = setting.split("=")[0]
        # Here we just iterate through Hyperparam. choices and
        # store the function call for later use
        if variable in plt_calls:
            plt_calls[variable].append(
                functools.partial(plt.plot, res[0], label=setting)
            )
        else:
            plt_calls[variable] = [
                functools.partial(plt.plot, res[0], label=setting)
            ]

    # Iterate through previously established function calls and plots
    for var, cmd_list in plt_calls.items():
        for cmd in cmd_list:
            cmd()  # plt.plot(...) for specific variable
        plt.legend()
        plt.yscale("log")
        plt.title(f"Training loss loss for different choices of {var}")
        plt.savefig(f"hyperparams_train_{var}.pdf")
        plt.show()


def explore_hyperparameters():
    """Runs model for different choices of weight decay,
    embedding size and learn rate"""
    weight_decays = (1e-4, 1e-3, 1e-2, 1e-1)
    embedding_size = (10, 100, 500, 1000, int(1e4))
    lr_rates = (1e-5, 1e-4, 1e-3, 1e-2)
    print("Testing EMBEDDING SIZE")
    for emb_size in embedding_size:
        testing_param = f"{emb_size = }"
        print(testing_param)
        hparams = Hyperparameters(
            embedding_size=emb_size,
            save_loss=testing_param
        )
        load_dataset_and_train(
            persisted_dataset_path="object_storage/HM_data.pckl",
            hyperparams=hparams
        )
    print("Testing WEIGHT DECAYS")
    for wd in weight_decays:
        testing_param = f"{wd = }"
        print(testing_param)
        hparams = Hyperparameters(weight_decay=wd, save_loss=testing_param)
        load_dataset_and_train(
            persisted_dataset_path="object_storage/HM_data.pckl",
            hyperparams=hparams
        )
    for lr in lr_rates:
        testing_param = f"{lr = }"
        print(testing_param)
        hparams = Hyperparameters(lr_rate=lr, save_loss=testing_param)
        load_dataset_and_train(
            persisted_dataset_path="object_storage/HM_data.pckl",
            hyperparams=hparams
        )


# Functions below are currently not in use, but can be practical


def heuristic_embedding_size(cardinality):
    # https://github.com/fastai/fastai/blob/master/fastai/tabular/model.py#L12
    return min(600, round(1.6 * cardinality**0.56))


def alternative_hyperparam_exploration(
    wds: Iterable,
    embszs: Iterable,
    lrs: Iterable,
    dataset_path=None,
    baseline: bool = True,
) -> dict:
    """Checks each combination of choices and prints out the one
    with best validation loss

    Args:
        wds (Iterable): List of weight decay
        embszs (Iterable): List of embedding sizes
        lrs (Iterable): List of learning rates
        dataset_path (str|None, optional): Path to dataset instance,
            if None will generate a new each time. Defaults to None.
        baseline (bool, optional): Flag if model to test is the
            baseline or extended. Defaults to True.

    Returns:
        dict: dictionary of parameter choices corresponding to best model
    """
    best_model = {}
    best_loss = np.inf
    for emb_size in embszs:
        for wd in wds:
            for lr in lrs:
                params = {
                    "embedding_size": emb_size,
                    "epochs": 20,
                    "save_loss": True,
                    "weight_decay": wd,
                    "lr_rate": lr,
                    "verbose": True,
                    "validation_frequency": 1,
                }
                logging.debug(
                    "Training 20 epochs of " +
                    f"{'baseline' if baseline else 'extended'} model." +
                    f"Settings: {lr = }, {wd = }, {emb_size = }"
                )
                loss = load_dataset_and_train(
                    persisted_dataset_path=dataset_path,
                    hyperparams=Hyperparameters(**params),
                    baseline=baseline,
                    save_model=True,
                )
                logging.debug(f"Last epoch loss: {loss}")
                if loss < best_loss:
                    best_model = params
                    best_loss = loss
                    logging.debug(f"Found better model:\n{best_model}\n--")
    return best_model


def split_test_set_file():
    """Method to make a 70-30 split in dataset, not in use"""
    full_set = pd.read_csv(
        "dataset/transactions_train.csv", dtype={"article_id": str}
    )
    num_train = int(len(full_set) * 0.7)
    num_test = len(full_set) - num_train
    test_idx = np.random.randint(0, len(full_set), size=num_test)
    full_set.iloc[test_idx].to_csv("dataset/tr_test.csv")
    full_set.drop(test_idx).to_csv("dataset/tr_train.csv")


# <<<<< UTILITIES


# >>>>> INFERENCE


def predictions_aggregator(data: Data_HM, by_index: bool = True, k: int = 12, *, article_data=None):
    """Get k top predictions for customer only based on
    what index group it has the most purchases in"""
    train = data.get_data_from_subset(data.train)
    train = train[train["label"] == 1]
    valid = data.get_data_from_subset(data.val)
    customers = valid.loc[valid["label"] == 1, "customer_id"].unique()
    popular = get_k_most_purchased(train["article_id"].nunique(), train).tolist()
    seen = train.groupby("customer_id")["article_id"].agg(set).to_dict()
    rankings, favorites = {}, {}
    if by_index:
        if "index_group_no" not in train:
            groups = _extend_row_data(data, [], ["index_group_no"], article_data=article_data)
            train = train.assign(index_group_no=groups.loc[train.index, "index_group_no"])
        rankings = {group: get_k_most_purchased(len(txns), txns).tolist()
                    for group, txns in train.groupby("index_group_no")}
        favorites = train.groupby("customer_id")["index_group_no"].agg(
            lambda groups: groups.mode().iloc[0]
        ).to_dict()

    predictions = {}
    for customer in customers:
        excluded = seen.get(customer, set()).copy()
        candidates = chain(rankings.get(favorites.get(customer), ()), popular)

        def unseen_items():
            for article in candidates:
                if article not in excluded:
                    excluded.add(article)
                    yield article

        predictions[customer] = [list(islice(unseen_items(), max(0, k)))]
    return predictions


@torch.inference_mode()
def rank_customers(model, data, k: int = 12, baseline: bool = False) -> dict:
    """Rank training-catalog articles for warm users with held-out purchases."""
    model.eval()
    train = data.get_data_from_subset(data.train)
    train = train[train["label"] == 1]
    valid = data.get_data_from_subset(data.val)
    warm = train[train["customer_id"].isin(valid.loc[valid["label"] == 1, "customer_id"])]
    if k <= 0 or warm.empty:
        return {}
    customer_fields = ["customer_id"] if baseline else ["customer_id", "age"]
    article_fields = ["article_id"] if baseline else ["article_id", "garment_group_no", "index_group_no"]
    customers = warm.drop_duplicates("customer_id")[customer_fields]
    catalog = train.drop_duplicates("article_id").sort_values("article_id")[article_fields]
    device = next(model.parameters()).device
    articles = torch.as_tensor(catalog.to_numpy(dtype=np.int64, copy=True), device=device)
    seen_rows = warm.groupby("customer_id")["article_id"].agg(set)
    catalog_positions = {article: pos for pos, article in enumerate(catalog["article_id"])}
    predictions = {}
    for customer, *features in customers.itertuples(index=False, name=None):
        scores = []
        for batch in articles.split(max(data.batch_size, 256)):
            user = torch.full_like(batch[:, 0], customer)
            if baseline:
                pred = model(user, batch[:, 0])
            else:
                age = torch.full_like(user, features[0])
                inputs = torch.stack((user, batch[:, 0], age, batch[:, 1], batch[:, 2]), dim=1)
                pred = model(inputs)
            scores.append(pred.flatten())
        scores = torch.cat(scores)
        seen = seen_rows[customer]
        scores[[catalog_positions[item] for item in seen]] = -torch.inf
        order = torch.argsort(scores, descending=True, stable=True)[:min(k, len(articles) - len(seen))]
        predictions[customer] = [articles[order, 0].tolist()]
    return predictions


def topk_for_all_customers(
    model_path,
    test_data,
    k: int = 12,
    baseline: bool = False,
    n_customer_threshold: int = 100,
    remove_pth_file_after_load: bool = False,
) -> dict:
    """Load a checkpoint, then rank articles. The old batching argument is retained."""
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model = load_model(baseline, test_data, emb_sz=state["customer_embed.weight"].shape[1],
                       bias="customer_bias.weight" in state)
    if not baseline:
        # Legacy checkpoints may have different feature-table sizes.
        feature_sizes = {
            "age_embed": int(test_data.df_id["age"].where(test_data.df_id["age"] > 0, 36).max()),
            "indexgroup_embed": int(test_data.df_id["index_group_no"].max()),
            "garmentgroup_embed": int(test_data.df_id["garment_group_no"].max()) - 1000,
        }
        for name, required in feature_sizes.items():
            current = getattr(model, name)
            size, dim = state[f"{name}.weight"].shape
            if size < required:
                raise ValueError(f"Checkpoint {name} has {size} rows; data requires {required}")
            if size != current.num_embeddings:
                setattr(model, name, torch.nn.Embedding(size, dim, device=current.weight.device))
    model.load_state_dict(state)
    predictions = rank_customers(model, test_data, k=k, baseline=baseline)
    if remove_pth_file_after_load:
        os.remove(model_path)
    return predictions


@torch.inference_mode()
def compute_map(
    best_preds: dict,
    test_data: Data_HM,
    k: int = 12,
    use_all_data_as_ground_truth: bool = False,
) -> np.ndarray:
    """Compute average precision @k for predicted entries
    `out_dict` from previous function

    Args:
        best_preds (dict): Output dictionary from
                topk_from_all_customers function
        test_data (Data_HM): Dataset object
        k (int, optional): Cutoff. Defaults to 12.
        use_all_data_as_ground_truth (bool, optional): Bool flag, if False
                will only consider validation set. Defaults to False.

    Returns:
        np.ndarray: Average precision for all customers with relevant items; its
        .mean() is the MAP@k value
    """
    if use_all_data_as_ground_truth:
        logging.debug("Returning best predicted values back to true IDs ...")
        decoded_preds = dict()
        for key, v in best_preds.items():
            unenc_k = test_data.le_cust.inverse_transform([key])[0]
            unenc_v = test_data.le_art.inverse_transform(v[0])
            decoded_preds[unenc_k] = [unenc_v]
        best_preds = decoded_preds  # Overwrites best_preds

        # Ground truth from entire database:
        logging.debug("Reading ground truth ...")
        ground_truth = pd.read_pickle("object_storage/transactions.pckl")
        # # Alternative method if csv is stored to disk.
        # ground_truth = pd.read_csv(
        #     "dataset/transactions_train.csv",
        #     dtype={"article_id": str},
        #     usecols=["customer_id", "article_id"],
        # )

        ground_truth = ground_truth[
            ground_truth["customer_id"].isin(list(best_preds.keys()))
        ]
        logging.debug("Grouping ground truth by customer")
        ground_truth = (
            ground_truth
            .groupby("customer_id")
            .agg({"article_id": list})
            .reset_index()
        )
        logging.debug(f"Head of ground_truth\n{ground_truth.head()}")
    else:
        logging.debug("Loading only data in validation set")
        valid = test_data.get_data_from_subset(test_data.val)
        ground_truth = (
            valid[valid["label"] == 1]
            .groupby("customer_id")
            .agg({"article_id": list})
            .reset_index()
        )
    return np.array([
        metric.apk(k, best_preds.get(customer, [[]])[0], articles)
        for customer, articles in ground_truth.itertuples(index=False, name=None)
    ], dtype=float)


def try_except_action(action):
    """Customer that encapsulates (void) function in try-except block"""

    def wrapper():
        action_name = action.__name__
        try:
            action()
        except Exception as e:
            logging.exception(f"Exception in {action_name}!\n{e}")
        else:
            logging.debug(
                f"Successfully done with action {action_name}. Exiting ..."
                )

    return wrapper


@try_except_action
def action_hyperparams():
    logging.debug("Starting param exploration for extended model")

    alternative_hyperparam_exploration(
        wds=(1e-4, 1e-3, 1e-1),
        embszs=(500, 100, 1000),
        lrs=(1e-2, 1e-3, 1e-4),
        dataset_path="object_storage/dataset-2022.11.26.12.04.pckl",
        baseline=False,
    )
    logging.debug("Starting hyperparameter exploration of baseline")
    alternative_hyperparam_exploration(
        wds=(1e-4, 1e-3, 1e-1),
        embszs=(500, 100, 1000),
        lrs=(1e-2, 1e-3, 1e-4),
        dataset_path="object_storage/dataset-2022.11.26.12.04.pckl",
        baseline=True,
    )


@try_except_action
def action_map():
    logging.debug("Computing MAP for model")
    data = read_dataset_obj(
        "object_storage/dataset-2022.11.26.12.04.pckl"
    )  # 200k samples
    # # Computes MAP for aggregation predictions first.
    # First: aggregation not index group-based
    res_simple_agg_full = compute_map(
        predictions_aggregator(data, by_index=False), data, 12, True
    )
    res_simple_agg_valid = compute_map(
        predictions_aggregator(data, by_index=False), data, 12, False
    )
    logging.info(
        f"With all data: {res_simple_agg_full.mean()}, with validation data:" +
        f" {res_simple_agg_valid.mean()}."
    )

    res = compute_map(predictions_aggregator(data), data, 12, True)
    logging.info(f"With all data: {res.mean()}")
    res = compute_map(predictions_aggregator(data), data, 12, False)
    logging.info(f"With validation only: {res.mean()}")

    for name, model in zip(
        ["baseline", "extended"],
        [
            "1L8VmsQ3dRedgheUIAREvLBuH0PFxwTG8",
            "1-t_jh7ajCUZRSm2EwUK4cLqAcZ2-Q6zK"
        ],
    ):
        baseline_bool = name == "baseline"
        logging.debug(f"Downloading {name} model from drive...")
        mod_weights_path = load_from_gdrive(gd_id=model)
        from time import perf_counter

        time_start = perf_counter()
        predictions_dict = topk_for_all_customers(
            mod_weights_path,
            test_data=data,
            n_customer_threshold=200,
            remove_pth_file_after_load=True,
            baseline=baseline_bool,
        )
        logging.info(
            "Time spent finding the top k for " +
            f"{'baseline' if baseline_bool else 'extended'} model: " +
            f"{perf_counter() - time_start} seconds."
        )
        # Seemed to be OS-related issues to storing this, hence the try block
        try:
            save_dataset_obj(
                predictions_dict, "object_storage/preds-dec18.pckl"
            )
        except Exception as e:
            logging.exception(
                f"Unable to store predictions dict for some reason!\n{e}"
            )
            logging.exception("Using fallback which is to paste all data:")
            logging.debug(f"\n{predictions_dict}")
        logging.debug("Finished making predictions, now computing MAP")
        average_precision = compute_map(
            predictions_dict, data, use_all_data_as_ground_truth=False
        )
        logging.info(f"Computed MAP: {average_precision.mean()}")
        average_precision = compute_map(
            predictions_dict, data, use_all_data_as_ground_truth=True
        )
        logging.info(
            f"Now with full data: Computed MAP: {average_precision.mean()}"
        )


@try_except_action
def action_savemodel():
    logging.debug("Training model to save")
    hyperparams = Hyperparameters(
        lr_rate=1e-2,
        weight_decay=1e-4,
        embedding_size=500,
        save_loss="baseline200k",
        verbose=True,
    )
    logging.debug(f"With params {hyperparams.__dict__}")
    load_dataset_and_train(
        persisted_dataset_path="object_storage/dataset-2022.11.26.12.04.pckl",
        save_model=True,
        hyperparams=hyperparams,
        baseline=True,
    )


@try_except_action
def action_fulldata():
    # Baseline with full data - a couple of different settings
    load_dataset_and_train(
        transactions_path="object_storage/transactions.pckl",
        hyperparams=Hyperparameters(
            lr_rate=1e-2,
            min_lr=1e-3,
            epochs=10,
            weight_decay=0,
            dataset_cases=1_000_000,  # 2 * 31_788_324,
            dataset_portion_negatives=0.5,
            dataset_train_portion=0.7,
            dataset_batch_size=128,
            dataset_full=True,
            bias_nodes=False,
            save_loss="NO_BIAS",
        ),
    )
    load_dataset_and_train(
        transactions_path="object_storage/transactions.pckl",
        hyperparams=Hyperparameters(
            lr_rate=1e-2,
            min_lr=1e-3,
            epochs=10,
            weight_decay=0,
            dataset_cases=1_000_000,  # 2 * 31_788_324,
            dataset_portion_negatives=0.5,
            dataset_train_portion=0.7,
            dataset_batch_size=128,
            dataset_full=True,
            bias_nodes=True,
            save_loss="WITH_BIAS",
        ),
    )
    load_dataset_and_train(
        transactions_path="object_storage/transactions.pckl",
        hyperparams=Hyperparameters(
            lr_rate=1e-4,
            min_lr=1e-3,
            epochs=10,
            weight_decay=0,
            dataset_cases=1_000_000,  # 2 * 31_788_324,
            dataset_portion_negatives=0.5,
            dataset_train_portion=0.7,
            dataset_batch_size=128,
            dataset_full=True,
            bias_nodes=False,
        ),
    )
    load_dataset_and_train(
        transactions_path="object_storage/transactions.pckl",
        hyperparams=Hyperparameters(
            lr_rate=1e-5,
            min_lr=1e-3,
            epochs=10,
            weight_decay=0,
            dataset_cases=1_000_000,  # 2 * 31_788_324,
            dataset_portion_negatives=0.5,
            dataset_train_portion=0.7,
            dataset_batch_size=128,
            dataset_full=True,
            bias_nodes=False,
        ),
    )


@try_except_action
def action_baseline():
    logging.debug("Starting training of baseline - with some weight analysis")
    df0 = pd.read_pickle("object_storage/transactions.pckl")
    # Current data loads full dataset
    data = Data_HM_Complete(
        total_cases=2 * 31_788_324,
        portion_negatives=0.5,
        df_transactions=df0,
        batch_size=128,
        train_portion=0.7,
    )
    # Baseline model with \gamma = 0.01, \lambda = 0, n_emb = 500,
    # no bias nodes, embeddings sparse, sparseAdam optimizer
    model = load_model(
        baseline=True, data=data, emb_sz=500, bias=False, sparse=True
    )
    hyperparams = Hyperparameters(
        lr_rate=0.01,
        epochs=5,
        optimizer="SparseAdam",
        lossfnc=torch.nn.MSELoss,
        weight_decay=0,
        embedding_size=500,
        save_loss="sparseAdam",
        bias_nodes=False,
        verbose=True,
        dataset_full=True,
        min_lr=0.01,  # So that LR don't decrement dynamically
    )
    logging.debug(
        f"Starting training of model with parameters {hyperparams.__dict__}"
        )
    last_validation_loss = train(
        model, data, hyperparams, baseline=True, plot_loss=True
    )
    logging.debug(
        "Model done with training (and loss plots stored to disk). " +
        f"Last validation loss {last_validation_loss}"
    )
    # Prints info on the weights to log
    for parameter in model.named_parameters():
        max_value = parameter[1].detach().numpy().max()
        logging.info(f"Parameter {parameter[0]} has max value {max_value}")

    del model  # Ensuring the weights aren't part of new model
    model = load_model(baseline=True, data=data, emb_sz=500, bias=False)
    hyperparams = Hyperparameters(
        lr_rate=1e-2,
        weight_decay=0,
        embedding_size=500,
        save_loss=True,
        verbose=True
    )
    logging.debug(
        f"Starting training of model with parameters {hyperparams.__dict__}"
        )
    last_validation_loss = train(
        model, data, hyperparams, baseline=True, plot_loss=True
    )
    logging.debug(
        "Second model done with training (and loss plots stored to disk)"
        )

    # Prints info on the weights to log
    for parameter in model.named_parameters():
        max_value = parameter[1].detach().numpy().max()
        logging.info(f"Parameter {parameter[0]} has max value {max_value}")

    logging.debug("Finished action sucessfully. Exiting ...")


@try_except_action
def action_predvalues():
    """We load the model and predictions, and re-evaluate the model
    for the best predicitons to AFAP find the model's confidence"""
    data = read_dataset_obj("object_storage/dataset-2022.11.26.12.04.pckl")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline = True
    model = load_model(baseline=baseline, data=data, emb_sz=500, bias=True)
    mod_weights_path = load_from_gdrive(
        gd_id="1L8VmsQ3dRedgheUIAREvLBuH0PFxwTG8"
        )
    model.load_state_dict(
        torch.load(mod_weights_path, map_location=torch.device(device))
    )
    os.remove(mod_weights_path)
    with open("object_storage/preds-dec6.pckl", "rb") as f:
        best_predictions = pickle.load(f)
    prediction_values = {}
    logging.debug("All stuff has been loaded sucessfully.")

    model.eval()
    for customer_id, article_ids in best_predictions.items():
        article_tensor = torch.IntTensor(article_ids[0])  # Flatten list
        customer_tensor = torch.IntTensor([customer_id]).expand(
            article_tensor.shape[0]
        )
        prediction = model(customer_tensor, article_tensor)
        # Make 12-length list
        prediction_values[customer_id] = prediction.detach().numpy()
    logging.debug(
        "Done with finding predictions. Creating plot of confidence."
        )

    averages = []
    maxes = []
    for predictions in prediction_values.values():
        averages.append(predictions.mean())
        maxes.append(predictions.max())
    plt.plot(averages, "o", color="grey", markersize=1, label="Average value")
    plt.plot(maxes, "ro", markersize=1, label="Max value")
    plt.legend()
    plt.xlabel("Customer index ID")
    plt.ylabel("Confidence (0%-100%)")
    save_path = "average_prediction_confidence.png"
    plt.savefig(save_path)
    logging.debug(f"Saved plot to {save_path}")


def action_sample():
    """Compare the existing recommenders on the same bundled-data holdout."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    customers, articles, transactions = load_min_data([
        f"dataset_sample/{name}_min.csv"
        for name in ("customer", "articles", "transactions")
    ])
    data = Data_HM_Complete(
        2 * len(transactions), 0.5, transactions, 128,
        train_portion=0.7, random_seed=42,
    )
    train_rows = data.get_data_from_subset(data.train).query("label == 1")
    valid_rows = data.get_data_from_subset(data.val).query("label == 1")
    held_out = valid_rows.drop_duplicates(["customer_id", "article_id"])
    coverage = held_out["article_id"].isin(train_rows["article_id"]).mean()
    print(f"Random pair holdout: {valid_rows.customer_id.nunique()} customers; "
          f"{coverage:.1%} of held-out pairs have an article in the training catalog.")
    popularity = predictions_aggregator(data, by_index=False)
    category_popularity = predictions_aggregator(data, article_data=articles)
    for name, predictions in (("Popularity", popularity), ("Category popularity", category_popularity)):
        print(f"{name}: MAP@12 = {compute_map(predictions, data).mean():.6f}")
    params = Hyperparameters(epochs=20, lr_rate=0.01, embedding_size=32, save_loss=False)
    for name, baseline in (("Matrix factorization", True), ("Extended model", False)):
        torch.manual_seed(42)
        model = load_model(baseline, data, params.embedding_size,
                           customer_data=customers, article_data=articles)
        loss = train(model, data, params, baseline)
        predictions = {**popularity, **rank_customers(model, data, baseline=baseline)}
        print(f"{name}: MAP@12 = {compute_map(predictions, data).mean():.6f}; "
              f"validation BCE = {loss:.4f}")


if __name__ == "__main__":

    logging.basicConfig(
        filename="ssh_run.log",
        # encoding="utf-8", # Not present in Python 3.8 so commented out
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-action", help="What type of action to run...")
    args = parser.parse_args()
    action = args.action
    logging.debug(f"4-shh-compatible called with action flag: {action}")
    possible_actions = (
        "(sample, hyperparams, map, savemodel, baseline, fulldata, predvalues)"
    )

    if action == "sample":
        action_sample()
    elif action == "hyperparams":
        action_hyperparams()
    elif action == "map":
        action_map()
    elif action == "savemodel":
        action_savemodel()
    elif action == "baseline":
        action_baseline()
    elif action == "fulldata":
        action_fulldata()
    elif action == "predvalues":
        action_predvalues()
    elif action is None:
        print(f"Please provide -action flag when running {possible_actions}")
    else:
        print(f"Action not recognized. Possible actions: {possible_actions}")
